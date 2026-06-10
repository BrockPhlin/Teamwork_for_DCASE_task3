import os
import numpy as np
import torch
import soundfile as sf
from scipy.spatial import cKDTree

# ── Import from companion LAM script (save Document-2 as lam_model.py) ────────
from lam_model import (
    UpLAM,
    get_field,
    cart2eq,
    wrapped_rad2deg,
    get_visibility_matrix,
    _UPLAM_MIC_INDICES_,
    load_checkpoint,
)

# RIR convolver is owned by augmentation.py (徐莘宁's module).
# Optional import: if augmentation.py is in the import path.
try:
    from augmentation import RirConvolver
except ImportError:
    RirConvolver = None

# ── Dasheng pretrained audio encoder (徐莘宁's optional semantic stream) ───────
# 86M-param self-supervised MAE encoder from mispeech/dasheng-base, 768-dim
# output.  Optional: only used if the user passes a DashengWrapper into the
# extractor.  Requires `pip install transformers huggingface_hub` (auto-installs
# when the wrapper is first constructed).  trust_remote_code=True is needed
# because Dasheng ships custom modeling code on HuggingFace.
try:
    import transformers  # noqa: F401  (probe for import-error message)
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False

# ── Constants (must stay in sync with main training script) ───────────────────
IMG_W              = 360
IMG_H              = 180
NUM_ACOUSTIC_BANDS = 9       # UpLAM num_bands=9 → 9 output spatial maps
FS                 = 24000   # expected sample rate of all WAV files

# ── Derived timing constants ──────────────────────────────────────────────────
# These mirror the defaults inside get_visibility_matrix / form_visibility.
# If you ever change T_sti there, change it here too.
T_STI_S            = 10e-3                              # 10 ms per STI frame
N_STFT             = int(FS * T_STI_S)              # 240 samples per STI frame
N_BLK              = 10                             # STI frames per visibility frame
SAMPLES_PER_FRAME  = N_BLK * N_STFT                # 2400 samples per video/vis frame

# ── Pre-compute sphere → equirectangular nearest-neighbour mapping ─────────────
# Done once at import time; applying it later is a single fancy-index op.
_R_field               = get_field()                      # (3, N_px)
_, _R_el_rad, _R_az_rad = cart2eq(*_R_field)
_R_el_deg, _R_az_deg   = wrapped_rad2deg(_R_el_rad, _R_az_rad)

_sphere_pts = np.column_stack([_R_az_deg, _R_el_deg])    # (N_px, 2)

# Equirectangular grid:  az -180→+180 left→right,  el +90→-90 top→bottom
_az_lin = np.linspace(-180,  180, IMG_W)
_el_lin = np.linspace(  90,  -90, IMG_H)
_AZ, _EL = np.meshgrid(_az_lin, _el_lin)
_grid_pts  = np.column_stack([_AZ.ravel(), _EL.ravel()])  # (IMG_H*IMG_W, 2)

_kd_tree   = cKDTree(_sphere_pts)
_, _NN_IDX = _kd_tree.query(_grid_pts)   # (IMG_H*IMG_W,) — computed once
# ──────────────────────────────────────────────────────────────────────────────


def _latent_to_equirect_single(latent_np: np.ndarray) -> np.ndarray:
    """
    Project a single UpLAM frame's spatial activations to an equirectangular image.

    Parameters
    ----------
    latent_np : np.ndarray, shape (n_bands, N_px)

    Returns
    -------
    np.ndarray, shape (n_bands, IMG_H, IMG_W), float32, values in [0, 1]

    The horizontal flip corrects the mirror between the acoustic field
    and the camera's azimuth convention.
    """
    n_bands, N_px = latent_np.shape
    out = np.zeros((n_bands, IMG_H, IMG_W), dtype=np.float32)
    
    # 1. Scatter to 2D grid
    for b in range(n_bands):
        band = latent_np[b]                               # (N_px,)
        img  = band[_NN_IDX].reshape(IMG_H, IMG_W)       # scatter to 2-D
        out[b] = img[:, ::-1]                            # horizontal flip
            
    return out


# ── WAV path helper ────────────────────────────────────────────────────────────

def wav_path_from_seq_dir(seq_dir: str, frames_base: str, mic_base: str) -> str:
    """
    Derives the WAV path from the frame directory.
    Handles empty frames_base (audio-only mode, no RGB frames).
    """
    if frames_base:
        rel = os.path.relpath(seq_dir, frames_base)
    else:
        rel = seq_dir  # use full relative path to preserve split subdirectory
    split_name = os.path.dirname(rel)
    seq_name = os.path.basename(rel)
    return os.path.join(mic_base, split_name, seq_name + ".wav")


# ── DashengWrapper (optional semantic stream, 徐莘宁's 优化2) ───────────────────

class DashengWrapper:
    """
    Thin wrapper around `mispeech/dasheng-base` (86M-param, MAE-pretrained
    audio encoder, 768-dim output) for use as a per-frame semantic prior.

    Why:  Dasheng is a strong general-purpose audio encoder trained on
    272k hours of diverse audio (speech / music / environmental).  Plugging
    its 768-dim embedding in as an extra "what sound is here" channel lets
    the Mask R-CNN audio stem use class-level semantic context that the
    LAM spatial stream cannot provide.

    How:  For each 100 ms frame we read a centred 1 s window from the WAV
    (Dasheng expects ~1 s of audio for a meaningful mel-spectrogram), feed
    it through the model, and mean-pool the 25 patch tokens down to a
    single 768-dim vector.  The vector is then projected to n_dasheng_bands
    via a fixed random Gaussian matrix (frozen, no learned parameters) and
    broadcast to (n_dasheng_bands, H, W) before being concatenated to the
    9 UpLAM acoustic bands.

    The model is loaded lazily on first call to embed_frame() so that
    construction of the wrapper is essentially free when the feature is
    disabled.  set_epoch() is a no-op kept for API symmetry with the other
    augmentors (the Dasheng embedding is deterministic for a given slice).

    Parameters
    ----------
    model_id : str
        HuggingFace model id (default: "mispeech/dasheng-base").  Can also
        be a local directory containing the same files.
    cache_dir : str or None
        Where HuggingFace caches the downloaded model.  None → default
        (~/.cache/huggingface/hub).
    device : str
        "cuda" / "cpu" / "auto".  Auto picks cuda if available.
    context_seconds : float
        Window size (in seconds) centred on each frame for Dasheng.  1.0 s
        matches Dasheng's pre-training context; shorter windows give very
        noisy embeddings because the mel-spectrogram has too few frames.
    """

    EMBED_DIM = 768
    DASHENG_SR = 16000

    def __init__(
        self,
        model_id: str   = "mispeech/dasheng-base",
        cache_dir: str  = None,
        device: str     = "auto",
        context_seconds: float = 1.0,
    ):
        self.model_id        = model_id
        self.cache_dir       = cache_dir
        self.context_seconds = float(context_seconds)
        self._context_samples_24k = int(round(context_seconds * FS))   # use project FS for slicing
        # ``FS`` is 24000 (project constant).  ``DASHENG_SR`` is 16000 (model
        # requirement); we resample at inference time.

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Lazy-loaded on first embed_frame() call so construction is free
        # when Dasheng is disabled.
        self._model          = None
        self._feature_extractor = None
        self._loaded         = False

        # Per-recording frame-index → 768-dim embedding cache.  Same
        # pattern as the extractor's UpLAM result cache: per-worker, not
        # shared across DataLoader workers.
        from collections import OrderedDict
        self._embed_cache: "OrderedDict" = OrderedDict()
        self._embed_cache_max = 256       # 256 × 768 × 4B ≈ 0.8 MB per worker

        # Fixed random Gaussian projection (768 → up to N bands).  We
        # materialise up to a generous upper bound at first use and slice.
        # No learned parameters here — the audio conv learns to use it.
        self._proj_max_bands = 16
        rng = np.random.default_rng(0xD45_3E_5C)  # fixed seed → reproducible
        self._proj_W = rng.standard_normal(
            (self.EMBED_DIM, self._proj_max_bands)
        ).astype(np.float32) / np.sqrt(self.EMBED_DIM)

    @property
    def enabled(self) -> bool:
        return True   # wrapper is always "enabled" once constructed; gating happens upstream

    def set_epoch(self, epoch: int):
        """No-op — Dasheng inference is deterministic for a given audio slice."""
        return

    def clear_cache(self):
        self._embed_cache.clear()

    def _load_model(self):
        if self._loaded:
            return
        if not _HAS_TRANSFORMERS:
            raise ImportError(
                "Dasheng needs the `transformers` package.  Run:\n"
                "    pip install transformers\n"
                "(and a first call will auto-download ~341 MB from HuggingFace)."
            )
        from transformers import AutoModel, AutoFeatureExtractor
        print(f"[Dasheng] Loading {self.model_id} on {self.device} ...")
        self._feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_id, cache_dir=self.cache_dir, trust_remote_code=True
        )
        self._model = AutoModel.from_pretrained(
            self.model_id, outputdim=None, cache_dir=self.cache_dir,
            trust_remote_code=True
        ).to(self.device).eval()
        self._loaded = True
        print(f"[Dasheng] Loaded.  embed_dim={self.EMBED_DIM}, sr={self.DASHENG_SR}")

    def _read_context_window(self, wav_path: str, frame_idx: int) -> np.ndarray:
        """
        Read a centred ``context_seconds`` window (in samples at FS=24 kHz)
        from ``wav_path`` around ``frame_idx`` * SAMPLES_PER_FRAME.
        Pad-with-zeros at the start/end of the file when the window would
        hang over.  Returns mono float32 of length self._context_samples_24k.
        """
        centre = int(frame_idx) * SAMPLES_PER_FRAME + SAMPLES_PER_FRAME // 2
        half   = self._context_samples_24k // 2
        start  = max(0, centre - half)
        n      = self._context_samples_24k
        try:
            audio, file_sr = sf.read(
                wav_path, start=start, frames=n, always_2d=True, dtype="float32"
            )
        except Exception:
            audio = np.zeros((n, 1), dtype=np.float32)
            file_sr = FS

        # Left-pad if we were near the start of the file
        if audio.shape[0] < n:
            pad = np.zeros((n - audio.shape[0], audio.shape[1]), dtype=np.float32)
            audio = np.concatenate([pad, audio], axis=0)

        # Take channel 0 (mono) for Dasheng; mix to mono if multichannel
        if audio.shape[1] == 1:
            mono = audio[:, 0]
        else:
            mono = audio.mean(axis=1)
        return mono  # (n,) float32

    @torch.no_grad()
    def embed_frame(self, wav_path: str, frame_idx: int) -> np.ndarray:
        """
        Return the 768-dim Dasheng embedding for the given frame's centred
        1 s context window.  Cached per (wav_path, frame_idx) up to
        ``_embed_cache_max`` entries (LRU).
        """
        cache_key = (wav_path, int(frame_idx))
        if cache_key in self._embed_cache:
            arr = self._embed_cache.pop(cache_key)
            self._embed_cache[cache_key] = arr
            return arr

        if not self._loaded:
            self._load_model()

        mono_24k = self._read_context_window(wav_path, frame_idx)  # (n,) float32

        # Resample 24 kHz → 16 kHz with a simple linear interpolation.
        # scipy.signal.resample_poly is exact but slow; for 1 s of audio
        # this is sub-millisecond.  If unavailable, fall back to a manual
        # stride-decimate + linear-interp.
        try:
            from scipy.signal import resample_poly
            mono_16k = resample_poly(mono_24k, up=2, down=3)
        except Exception:
            # Fallback: trivial decimation by 1.5 via linear interp.
            n_out = int(round(len(mono_24k) * self.DASHENG_SR / FS))
            xp    = np.linspace(0, 1, len(mono_24k))
            xq    = np.linspace(0, 1, n_out)
            mono_16k = np.interp(xq, xp, mono_24k).astype(np.float32)

        inputs = self._feature_extractor(
            mono_16k, sampling_rate=self.DASHENG_SR, return_tensors="pt"
        )
        input_values = inputs.input_values.to(self.device)
        outputs      = self._model(input_values=input_values)
        emb = outputs.logits[0].detach().cpu().float().numpy()   # (768,)

        # LRU insert
        self._embed_cache[cache_key] = emb
        if len(self._embed_cache) > self._embed_cache_max:
            self._embed_cache.popitem(last=False)
        return emb

    def project(self, emb_768: np.ndarray, n_bands: int) -> np.ndarray:
        """
        Fixed random Gaussian projection:  768 → n_bands.
        ``n_bands`` is clamped to ``_proj_max_bands``; caller is expected
        to pass a small number (1-4).
        """
        n_bands = int(n_bands)
        if n_bands > self._proj_max_bands:
            raise ValueError(
                f"n_bands={n_bands} > DashengWrapper._proj_max_bands="
                f"{self._proj_max_bands}; raise the cap or reduce N_DASHENG_BANDS."
            )
        return emb_768 @ self._proj_W[:, :n_bands]


# ── Main extractor class ───────────────────────────────────────────────────────

class AcousticFeatureExtractor:
    """
    Lazily extracts equirectangular acoustic images one video frame at a time.
    For each call to get_frame_bands():

      1. soundfile.read() seeks to the exact byte offset for that frame and
         reads SAMPLES_PER_FRAME (2400) samples — no full-file load.
      2. get_visibility_matrix() computes 1 visibility matrix from that slice.
      3. UpLAM runs on the single-frame batch.
      4. The result is projected to equirectangular and returned as a tensor.
      5. (Optional) Dasheng semantic embedding is concatenated as n_dasheng_bands
         extra channels — the same value is broadcast across (H, W) because
         Dasheng is a "what sound is here" prior, not a spatial map.

    A small LRU result-cache keyed by (wav_path, frame_idx) avoids repeating
    the UpLAM call when a specific worker requests the same frame twice
    (e.g. repeated access via dataset repeats or intra-batch augmentations).

    NOTE: Because DataLoader workers operate in isolated memory spaces,
    this cache is local to each worker, not shared across num_workers.

    Parameters
    ----------
    uplam_checkpoint : str
        Path to the UpLAM .pth file.
    device : torch.device
    num_bands : int
        Must match the UpLAM model's num_bands (default 9).
    result_cache_size : int
        How many (wav, frame) results to keep in RAM.  Each entry is
        ~9 * 180 * 360 * 4 bytes ≈ 2.3 MB, so 128 entries ≈ 300 MB per worker.
    dasheng_wrapper : DashengWrapper or None
        If provided AND ``n_dasheng_bands`` > 0, every frame gets a 768-dim
        Dasheng embedding that is projected to ``n_dasheng_bands`` channels
        and concatenated to the UpLAM output.  The wrapper is loaded lazily.
    n_dasheng_bands : int
        Number of extra acoustic channels to add from the Dasheng embedding.
        0 (default) disables the feature entirely.
    """

    def __init__(
        self,
        uplam_checkpoint: str = "checkpoints/UpLAM.pth",
        device: torch.device  = torch.device("cpu"),
        num_bands: int        = NUM_ACOUSTIC_BANDS,
        result_cache_size: int = 128,
        rir_convolver=None,            # optional RirConvolver from augmentation.py
        noise_mixer=None,             # optional NoiseMixer from augmentation.py
        gain_randomizer=None,         # optional GainRandomizer from augmentation.py
        spec_time_n_masks:   int   = 0,    # SpecAugment time-mask on audio
        spec_time_max_frac:  float = 0.1,
        dasheng_wrapper=None,         # optional DashengWrapper (优化2)
        n_dasheng_bands:     int   = 0,    # number of extra channels from Dasheng
    ):
        self.device              = device
        self.num_bands           = num_bands
        self.result_cache_size   = result_cache_size
        self.rir_convolver       = rir_convolver     # may be None
        self.noise_mixer         = noise_mixer       # may be None
        self.gain_randomizer     = gain_randomizer   # may be None
        self.spec_time_n_masks   = int(spec_time_n_masks)
        self.spec_time_max_frac  = float(spec_time_max_frac)
        self.dasheng_wrapper     = dasheng_wrapper   # may be None
        self.n_dasheng_bands     = max(0, int(n_dasheng_bands))

        # LRU result cache:  (wav_path, frame_idx) -> torch.Tensor (9, H, W)
        from collections import OrderedDict
        self._result_cache: "OrderedDict" = OrderedDict()

        # Per-file metadata cache: wav_path -> total_frames (int)
        # Avoids re-opening the file just to check its length.
        self._file_meta: dict = {}

        # Build UpLAM
        self.model = UpLAM(num_bands=num_bands).to(device)
        if os.path.exists(uplam_checkpoint):
            state = load_checkpoint(uplam_checkpoint, device)
            self.model.load_state_dict(state)
            print(f"[Acoustic] UpLAM loaded from {uplam_checkpoint}")
        else:
            print(
                f"[Acoustic] WARNING: checkpoint not found at '{uplam_checkpoint}'. "
                "Acoustic channels will be noise."
            )
        self.model.eval()

    # ------------------------------------------------------------------
    def set_epoch(self, epoch: int):
        """
        Tell the feature extractor a new epoch has started. Used to clear
        per-wav caches for RIR / noise / gain so a new random choice is
        made for every recording on the next epoch.
        Safe to call even when all augmentors are disabled.
        """
        for aug in (self.rir_convolver, self.noise_mixer, self.gain_randomizer):
            if aug is not None and hasattr(aug, "set_epoch"):
                aug.set_epoch(epoch)
        # Dasheng wrapper has its own per-frame embed cache; clear it too so
        # the next epoch doesn't carry stale entries (Dasheng is deterministic
        # so clearing is mostly memory hygiene, not a re-randomisation).
        if self.dasheng_wrapper is not None and hasattr(self.dasheng_wrapper, "set_epoch"):
            self.dasheng_wrapper.set_epoch(epoch)

    # ------------------------------------------------------------------
    def _total_frames(self, wav_path: str) -> int:
        """Return the number of video-aligned frames available in this WAV."""
        if wav_path not in self._file_meta:
            info = sf.info(wav_path)
            # soundfile reports sample rate; verify alignment
            if info.samplerate != FS:
                print(
                    f"[Acoustic] WARNING: {os.path.basename(wav_path)} is "
                    f"{info.samplerate} Hz, expected {FS} Hz. "
                    "Frame alignment may be off."
                )
            self._file_meta[wav_path] = info.frames // SAMPLES_PER_FRAME
        return self._file_meta[wav_path]

    # ------------------------------------------------------------------
    def _compute_one_frame(self, wav_path: str, frame_idx: int) -> torch.Tensor:
        """
        Core per-frame pipeline:
          read 2400-sample slice → visibility matrix → UpLAM → equirect tensor.
        """
        start = int(frame_idx) * SAMPLES_PER_FRAME

        # ── 1. Load the audio slice ───────────────────────────────────────────
        # sf.read with start= and frames= does a single seek + read — very fast.
        audio_slice, file_sr = sf.read(
            wav_path,
            start       = start,
            frames      = SAMPLES_PER_FRAME,
            always_2d   = True,
            dtype       = "float32",
            fill_value  = 0.0,   # handles zero-padding at EOF natively
        )
        # audio_slice: (SAMPLES_PER_FRAME, n_channels)

        # ── 1b. Optional RIR (room reverberation) augmentation ────────────────
        # Picks an RIR per wav_path (cached) so all frames of the same
        # recording see the same room, then convolves the audio slice.
        # RIR is direction-preserving → no label-coord transform needed here.
        if self.rir_convolver is not None and self.rir_convolver.enabled:
            self.rir_convolver.pick(wav_path)
            audio_slice = self.rir_convolver.apply(audio_slice)

        # ── 1c. Optional gain jitter (time-domain volume change) ─────────────
        if self.gain_randomizer is not None and self.gain_randomizer.enabled:
            self.gain_randomizer.pick(wav_path)
            audio_slice = self.gain_randomizer.apply(audio_slice)

        # ── 1d. Optional environment noise mixing (FSD50K etc.) ──────────────
        # Omnidirectional noise → no label-coord transform needed.
        if self.noise_mixer is not None and self.noise_mixer.enabled:
            self.noise_mixer.pick(wav_path)
            audio_slice = self.noise_mixer.apply(audio_slice)

        # ── 1e. SpecAugment time mask on raw audio (zero out sample range) ──
        # Use the spec_time_n_masks / spec_time_max_frac stored on the
        # noise_mixer-like augmentor side, but kept here for now.  We
        # source these from the gain_randomizer's companion slot — but
        # since SpecAugment on the audio is the cleanest place for time
        # masking, we drive it from a dedicated attribute on the extractor
        # if present.
        if getattr(self, "spec_time_n_masks", 0) and self.spec_time_n_masks > 0:
            from augmentation import spec_augment_time_mask
            audio_slice = spec_augment_time_mask(
                audio_slice,
                max_mask_frac = getattr(self, "spec_time_max_frac", 0.1),
                n_masks       = self.spec_time_n_masks,
            )

        # ── 1f. Optional Dasheng semantic embedding (768-dim) ──────────────────
        # Dasheng needs ~1s of audio to give a meaningful embedding, so we
        # read a centred 1s window from the file (handled inside the wrapper)
        # and run inference on mono ch0.  Output is mean-pooled to a single
        # 768-dim vector per frame.  Skipped entirely when the wrapper is None.
        if self.dasheng_wrapper is not None and self.n_dasheng_bands > 0:
            dash_emb = self.dasheng_wrapper.embed_frame(wav_path, frame_idx)
            # dash_emb: (768,) float32 numpy

        # ── 2. Channel selection ──────────────────────────────────────────────
        if audio_slice.shape[1] > len(_UPLAM_MIC_INDICES_):
            audio_slice = audio_slice[:, _UPLAM_MIC_INDICES_]

        # ── 3. Visibility matrix ──────────────────────────────────────────────
        # get_visibility_matrix on SAMPLES_PER_FRAME samples produces exactly
        # 1 visibility frame (shape: n_bands, 1, 4, 4).
        S_np, _ = get_visibility_matrix(
            audio_slice, fs=FS, nbands=self.num_bands + 1
        )
        # S_np: (n_bands, n_vis_frames, N_ch, N_ch)

        if S_np.shape[1] == 0:
            # Degenerate slice (all zeros)
            n_total = self.num_bands + self.n_dasheng_bands
            return torch.zeros(n_total, IMG_H, IMG_W, dtype=torch.float32)

        # ── 4. UpLAM ─────────────────────────────────────────────────────────
        # Permute to (n_vis_frames, n_bands, N_ch, N_ch) and take the first
        # (and only) frame as a batch of size 1.
        S_t = torch.from_numpy(S_np[:, :1, :, :]).to(self.device).permute(1, 0, 2, 3)
        # S_t: (1, n_bands, 4, 4)

        with torch.no_grad():
            _, latent = self.model(S_t)   # latent: (1, n_bands, N_px)

        latent_np = latent[0].cpu().float().numpy()   # (n_bands, N_px)

        # ── 5. Sphere → equirectangular ───────────────────────────────────────
        equirect = _latent_to_equirect_single(latent_np)   # (n_bands, H, W)

        # ── 6. Optional Dasheng bands (broadcast to full H × W) ───────────────
        # 768-dim embedding is projected to n_dasheng_bands via a fixed random
        # Gaussian matrix (frozen, no learned params).  The same projected
        # value is broadcast to all H × W pixels — Dasheng is a "what" channel
        # (no spatial info) that the audio conv learns to use as a class prior.
        if self.dasheng_wrapper is not None and self.n_dasheng_bands > 0:
            projected = self.dasheng_wrapper.project(dash_emb, self.n_dasheng_bands)
            # projected: (n_dasheng_bands,) float32
            dash_band = np.broadcast_to(
                projected[:, None, None], (self.n_dasheng_bands, IMG_H, IMG_W)
            ).astype(np.float32, copy=True)
            equirect = np.concatenate([equirect, dash_band], axis=0)

        return torch.from_numpy(equirect)

    # ------------------------------------------------------------------
    def get_frame_bands(self, wav_path: str, frame_idx: int) -> torch.Tensor:
        """
        Return a (9, IMG_H, IMG_W) float32 tensor for the given video frame.

        Handles missing files and out-of-range indices gracefully (zeros).
        Uses an LRU result cache so repeated requests are free.
        """
        cache_key = (wav_path, int(frame_idx))

        # ── LRU hit ───────────────────────────────────────────────────────────
        if cache_key in self._result_cache:
            tensor = self._result_cache.pop(cache_key)
            self._result_cache[cache_key] = tensor   # move to end (most recent)
            return tensor

        # ── Missing file ──────────────────────────────────────────────────────
        if not os.path.isfile(wav_path):
            # Warn once per path
            if wav_path not in self._file_meta:
                print(f"[Acoustic] WARNING: WAV not found -> zeros ({wav_path})")
                self._file_meta[wav_path] = 0
            n_total = self.num_bands + self.n_dasheng_bands
            return torch.zeros(n_total, IMG_H, IMG_W, dtype=torch.float32)

        # ── Out-of-range frame ────────────────────────────────────────────────
        total = self._total_frames(wav_path)
        if total == 0 or int(frame_idx) >= total:
            n_total = self.num_bands + self.n_dasheng_bands
            return torch.zeros(n_total, IMG_H, IMG_W, dtype=torch.float32)

        # ── Compute ───────────────────────────────────────────────────────────
        tensor = self._compute_one_frame(wav_path, frame_idx)

        # ── LRU insert ────────────────────────────────────────────────────────
        self._result_cache[cache_key] = tensor
        if len(self._result_cache) > self.result_cache_size:
            self._result_cache.popitem(last=False)   # evict oldest

        return tensor

    # ------------------------------------------------------------------
    def clear_cache(self):
        """Free result cache (call between train/val if RAM is tight)."""
        self._result_cache.clear()
