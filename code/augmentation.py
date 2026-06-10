import os
import torch
import numpy as np
import random
import torchvision.transforms.functional as TF

# Optional: only needed if RIR augmentation is enabled
try:
    import soundfile as sf
    from scipy.signal import fftconvolve
    _RIR_DEPS_AVAILABLE = True
except ImportError:
    _RIR_DEPS_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# RIR (Room Impulse Response) Convolver
# ─────────────────────────────────────────────────────────────────────────────
#
# Loads multi-channel RIRs (one WAV per "room") and convolves them with the
# raw multi-channel audio slice. The RIR choice is cached per (wav_path) so
# that all frames of the same recording are augmented with the same room,
# which is the natural unit of "acoustic scene" for SELD.
#
# Label linkage note: RIR convolution is direction-preserving — a sound at
# azimuth φ in the dry signal is still at azimuth φ after reverberation. So
# RIR does NOT require a label coordinate transform. The label-coord linkage
# only kicks in for the channel-swap augmentations below (Y/X/Z swaps).
# ─────────────────────────────────────────────────────────────────────────────

class RirConvolver:
    def __init__(
        self,
        rir_dir:    str   = None,
        sr:         int   = 24000,
        max_rir_len_s: float = 2.0,
        prob:       float = 0.0,
        normalize:  bool  = True,
    ):
        self.rir_dir      = rir_dir
        self.sr           = sr
        self.max_rir_len  = int(max_rir_len_s * sr)
        self.prob         = float(prob)
        self.normalize    = normalize
        self.rirs:        list = []
        self._rir_cache:  dict = {}      # wav_path -> rir_idx
        self.current_rir_idx: int = -1   # -1 = no RIR this sample

        if not _RIR_DEPS_AVAILABLE:
            print("[RirConvolver] WARNING: soundfile/scipy not available. "
                  "RIR augmentation disabled.")
            return

        if rir_dir is not None and os.path.isdir(rir_dir):
            self._load_rirs(rir_dir)
        else:
            print(f"[RirConvolver] WARNING: rir_dir={rir_dir!r} is not a "
                  "valid directory. RIR augmentation disabled.")

    # ------------------------------------------------------------------
    def _load_rirs(self, rir_dir: str):
        rirs = []
        for fname in sorted(os.listdir(rir_dir)):
            if not fname.lower().endswith(".wav"):
                continue
            path = os.path.join(rir_dir, fname)
            try:
                rir, file_sr = sf.read(path, always_2d=True, dtype="float32")
            except Exception as e:
                print(f"[RirConvolver] WARNING: failed to load {path}: {e}")
                continue
            if file_sr != self.sr:
                print(f"[RirConvolver] WARNING: {path} is {file_sr} Hz, "
                      f"expected {self.sr} Hz. Skipping.")
                continue
            if rir.ndim != 2 or rir.shape[1] < 1:
                continue
            if rir.shape[0] > self.max_rir_len:
                rir = rir[:self.max_rir_len]
            peak = float(np.max(np.abs(rir))) if rir.size else 0.0
            if peak > 0:
                rir = rir / peak
            rirs.append(rir.astype(np.float32))

        self.rirs = rirs
        if rirs:
            print(f"[RirConvolver] Loaded {len(rirs)} RIR(s) from {rir_dir}")
        else:
            print(f"[RirConvolver] WARNING: no valid RIRs in {rir_dir}")

    # ------------------------------------------------------------------
    def set_epoch(self, epoch: int):
        """Clear per-wav cache so a new RIR is chosen each epoch."""
        self._rir_cache.clear()

    # ------------------------------------------------------------------
    def pick(self, wav_path: str) -> int:
        """
        Pick a random RIR for the given wav_path. Returns the RIR index
        (also stored as self.current_rir_idx) or -1 if no RIR is applied.
        Same wav_path → same RIR within one epoch (caching by wav_path).
        """
        if not self.rirs or self.prob <= 0.0:
            self.current_rir_idx = -1
            return -1
        if random.random() >= self.prob:
            self.current_rir_idx = -1
            return -1
        if wav_path in self._rir_cache:
            self.current_rir_idx = self._rir_cache[wav_path]
        else:
            self.current_rir_idx = random.randrange(len(self.rirs))
            self._rir_cache[wav_path] = self.current_rir_idx
        return self.current_rir_idx

    # ------------------------------------------------------------------
    def apply(self, audio: np.ndarray) -> np.ndarray:
        """
        Convolve the (samples, channels) audio with the current RIR per channel.
        Returns audio of the same length (reverb tail truncated at the end).
        """
        if self.current_rir_idx < 0 or not self.rirs:
            return audio
        rir  = self.rirs[self.current_rir_idx]
        n_ch = min(audio.shape[1], rir.shape[1])
        out  = np.zeros_like(audio)
        for ch in range(n_ch):
            conv = fftconvolve(audio[:, ch], rir[:, ch], mode="full")
            out[:, ch] = conv[:audio.shape[0]]
        if self.normalize:
            orig_rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
            new_rms  = float(np.sqrt(np.mean(out   ** 2) + 1e-12))
            if new_rms > 0:
                out *= (orig_rms / new_rms)
        return out.astype(np.float32)

    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return len(self.rirs) > 0 and self.prob > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Noise Mixer (environment noise addition)
# ─────────────────────────────────────────────────────────────────────────────
#
# Picks a random noise clip from `noise_dir` and mixes it with the input
# audio at a target SNR (signal-to-noise ratio, in dB).  Same as RIR,
# the choice is cached per wav_path so a single recording is mixed with
# the same noise within an epoch.
#
# Label linkage: noise is omnidirectional (no spatial info) → no
# label-coord transform needed.  But the SAME noise within a recording
# keeps the audio consistent so a detector that listens for stable
# patterns can still localize the source through it.
# ─────────────────────────────────────────────────────────────────────────────

class NoiseMixer:
    def __init__(
        self,
        noise_dir:    str   = None,
        sr:           int   = 24000,
        prob:         float = 0.0,
        snr_db_range: tuple = (5.0, 20.0),
        min_noise_s:  float = 1.0,
    ):
        self.noise_dir     = noise_dir
        self.sr            = sr
        self.prob          = float(prob)
        self.snr_db_range  = snr_db_range
        self.min_noise_len = int(min_noise_s * sr)
        self.noise_files:  list = []   # list of (path, n_samples)
        self._noise_cache: dict = {}   # wav_path -> noise_idx
        self.current_noise_idx: int = -1
        self.current_snr_db: float = 0.0

        if not _RIR_DEPS_AVAILABLE:
            print("[NoiseMixer] WARNING: soundfile not available. "
                  "Noise mixing disabled.")
            return

        if noise_dir is not None and os.path.isdir(noise_dir):
            self._load_noises(noise_dir)
        else:
            print(f"[NoiseMixer] WARNING: noise_dir={noise_dir!r} is not a "
                  "valid directory. Noise mixing disabled.")

    # ------------------------------------------------------------------
    def _load_noises(self, noise_dir: str):
        for root, _, files in os.walk(noise_dir):
            for fname in files:
                if not fname.lower().endswith(".wav"):
                    continue
                p = os.path.join(root, fname)
                try:
                    info = sf.info(p)
                except Exception as e:
                    print(f"[NoiseMixer] WARNING: failed to read {p}: {e}")
                    continue
                if info.samplerate != self.sr:
                    continue
                if info.frames < self.min_noise_len:
                    continue
                self.noise_files.append((p, info.frames))
        if self.noise_files:
            print(f"[NoiseMixer] Loaded {len(self.noise_files)} noise clip(s) "
                  f"from {noise_dir}")
        else:
            print(f"[NoiseMixer] WARNING: no valid noise clips in {noise_dir}")

    # ------------------------------------------------------------------
    def set_epoch(self, epoch: int):
        self._noise_cache.clear()

    # ------------------------------------------------------------------
    def pick(self, wav_path: str, prob: float = None) -> int:
        if prob is None:
            prob = self.prob
        if not self.noise_files or prob <= 0.0:
            self.current_noise_idx = -1
            return -1
        if random.random() >= prob:
            self.current_noise_idx = -1
            return -1
        if wav_path in self._noise_cache:
            self.current_noise_idx = self._noise_cache[wav_path]
        else:
            self.current_noise_idx = random.randrange(len(self.noise_files))
            self._noise_cache[wav_path] = self.current_noise_idx
        self.current_snr_db = random.uniform(*self.snr_db_range)
        return self.current_noise_idx

    # ------------------------------------------------------------------
    def apply(self, audio: np.ndarray) -> np.ndarray:
        """
        Mix the current noise into `audio` at `current_snr_db`.
        audio: (samples, channels) float32.  Returns same shape.
        The noise is loaded lazily, cropped / tiled to match length, then
        scaled to hit the target SNR and added.
        """
        if self.current_noise_idx < 0 or not self.noise_files:
            return audio
        path, n_avail = self.noise_files[self.current_noise_idx]
        try:
            noise, file_sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception:
            return audio
        if file_sr != self.sr or noise.size == 0:
            return audio
        n_samples, n_ch = audio.shape

        # Random offset (so the same noise doesn't always start at 0)
        max_off = max(noise.shape[0] - n_samples, 0)
        off     = random.randint(0, max_off) if max_off > 0 else 0

        # Crop / tile to match audio length
        if noise.shape[0] >= n_samples:
            seg = noise[off:off + n_samples]
        else:
            # Tile the short noise to cover the full audio
            reps  = int(np.ceil(n_samples / noise.shape[0]))
            tiled = np.tile(noise, (reps, 1))
            seg   = tiled[off:off + n_samples]
        if seg.shape[0] < n_samples:
            # Pad with zeros if still short
            pad = np.zeros((n_samples - seg.shape[0], seg.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=0)

        # Match channel count (tile mono noise to all channels)
        if seg.shape[1] == 1 and n_ch > 1:
            seg = np.tile(seg, (1, n_ch))
        elif seg.shape[1] != n_ch:
            seg = seg[:, :1]
            if n_ch > 1:
                seg = np.tile(seg, (1, n_ch))

        # Scale to target SNR
        rms_sig = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
        rms_nse = float(np.sqrt(np.mean(seg   ** 2) + 1e-12))
        if rms_nse < 1e-9:
            return audio
        scale = rms_sig / (rms_nse * (10.0 ** (self.current_snr_db / 20.0)))
        seg  *= scale
        return (audio + seg).astype(np.float32)

    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return len(self.noise_files) > 0 and self.prob > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Gain Randomizer (time-domain gain jitter)
# ─────────────────────────────────────────────────────────────────────────────
#
# Multiplies the audio by a random gain in dB.  This is the "simplest
# time-domain augmentation" — equivalent to changing the source volume.
# Cached per wav_path for consistency within a recording.
# ─────────────────────────────────────────────────────────────────────────────

class GainRandomizer:
    def __init__(
        self,
        prob:        float = 0.0,
        gain_db_range: tuple = (-6.0, 6.0),
    ):
        self.prob           = float(prob)
        self.gain_db_range  = gain_db_range
        self._cache:        dict = {}   # wav_path -> gain_linear
        self.current_gain:  float = 1.0

    # ------------------------------------------------------------------
    def set_epoch(self, epoch: int):
        self._cache.clear()

    # ------------------------------------------------------------------
    def pick(self, wav_path: str) -> float:
        if self.prob <= 0.0 or random.random() >= self.prob:
            self.current_gain = 1.0
            return 1.0
        if wav_path in self._cache:
            self.current_gain = self._cache[wav_path]
        else:
            db = random.uniform(*self.gain_db_range)
            self.current_gain = float(10.0 ** (db / 20.0))
            self._cache[wav_path] = self.current_gain
        return self.current_gain

    # ------------------------------------------------------------------
    def apply(self, audio: np.ndarray) -> np.ndarray:
        if self.current_gain == 1.0:
            return audio
        return (audio * self.current_gain).astype(np.float32)

    # ------------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self.prob > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# SpecAugment (time mask on audio, frequency mask on tensor)
# ─────────────────────────────────────────────────────────────────────────────
#
# Time mask: zero out a contiguous range of samples in the audio slice
#   (operates at the audio level, before UpLAM feature extraction).
# Frequency mask: zero out a contiguous range of acoustic bands in the
#   9-band tensor (operates at the tensor level, in SeldAugmentor).
# ─────────────────────────────────────────────────────────────────────────────

def spec_augment_time_mask(
    audio: np.ndarray,
    max_mask_frac: float = 0.1,
    n_masks:       int   = 1,
) -> np.ndarray:
    """
    Zero out up to `n_masks` contiguous time regions in the audio.
    Each mask covers up to `max_mask_frac` of the total length.
    audio: (samples, channels) float32.
    """
    if n_masks <= 0 or max_mask_frac <= 0.0:
        return audio
    n = audio.shape[0]
    max_w = max(1, int(n * max_mask_frac))
    out = audio.copy()
    for _ in range(n_masks):
        w = random.randint(1, max_w)
        s = random.randint(0, max(n - w, 0))
        out[s:s + w, :] = 0.0
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _recompute_boxes_from_masks(masks: torch.Tensor) -> torch.Tensor:
    """
    Recompute tight axis-aligned bounding boxes from binary masks.

    masks : [N, H, W] bool
    returns [N, 4] float32  (x0, y0, x1, y1)

    x1 and y1 are *exclusive* (standard torchvision convention).
    """
    N     = masks.shape[0]
    boxes = torch.zeros(N, 4, dtype=torch.float32)
    for i in range(N):
        ys, xs = masks[i].nonzero(as_tuple=True)
        if xs.numel() == 0:
            continue

        x0 = xs.min().float()
        x1 = xs.max().float() + 1.0   
        y0 = ys.min().float()
        y1 = ys.max().float() + 1.0   

        boxes[i] = torch.tensor([x0, y0, x1, y1], dtype=torch.float32)
    return boxes


def _filter_empty_instances(target: dict) -> dict:
    masks = target["masks"]
    if masks.shape[0] == 0:
        return target

    valid = masks.flatten(1).any(dim=1)   # [N] bool
    if valid.all():
        return target

    out = dict(target)   
    per_instance_keys = (
        "boxes", "labels", "masks",
        "energy_maps", "energy_masks",
        "distances", "instance_ids",
    )
    for key in per_instance_keys:
        if key in out and isinstance(out[key], torch.Tensor) \
                and out[key].shape[0] == valid.shape[0]:
            out[key] = out[key][valid]
    return out


def _split_boundary_instances(target: dict, shift: int, img_w: int) -> dict:
    if shift == 0:
        return target

    masks = target["masks"]   # [N, H, W]
    N     = masks.shape[0]
    if N == 0:
        return target

    temp_boxes = _recompute_boxes_from_masks(masks)
    widths     = temp_boxes[:, 2] - temp_boxes[:, 0]

    has_left  = masks[:, :, :shift].flatten(1).any(dim=1)   
    has_right = masks[:, :, shift:].flatten(1).any(dim=1)   
    crosses   = has_left & has_right & (widths > img_w / 2.0)

    if not crosses.any():
        out          = dict(target)
        out["boxes"] = temp_boxes
        return out

    scalar_keys  = ("labels", "distances", "instance_ids")
    spatial_keys = ("energy_maps", "energy_masks")

    idx_rows:    list[int]          = []          
    new_masks:   list[torch.Tensor] = []
    new_spatial: dict[str, list]    = {k: [] for k in spatial_keys if k in target}

    for i in range(N):
        if not crosses[i]:
            idx_rows.append(i)
            new_masks.append(masks[i].unsqueeze(0))
            for k in new_spatial:
                new_spatial[k].append(target[k][i].unsqueeze(0))
        else:
            for is_left in (True, False):
                frag = masks[i].clone()
                if is_left:
                    frag[:, shift:] = False    
                else:
                    frag[:, :shift] = False    

                idx_rows.append(i)
                new_masks.append(frag.unsqueeze(0))

                for k in new_spatial:
                    sp = target[k][i].clone()
                    is_bool_field = sp.dtype == torch.bool
                    if is_left:
                        sp[:, shift:] = False if is_bool_field else 0.0
                    else:
                        sp[:, :shift] = False if is_bool_field else 0.0
                    new_spatial[k].append(sp.unsqueeze(0))

    out        = dict(target)
    idx_tensor = torch.tensor(idx_rows, dtype=torch.long)

    for key in scalar_keys:
        if key in out and isinstance(out[key], torch.Tensor) and out[key].shape[0] == N:
            out[key] = out[key][idx_tensor]

    out["masks"] = torch.cat(new_masks, dim=0)
    for k, parts in new_spatial.items():
        out[k] = torch.cat(parts, dim=0)

    out["boxes"] = _recompute_boxes_from_masks(out["masks"])

    return out


def _roll_target_spatial(target: dict, shift: int, dim: int = -1) -> dict:
    out             = dict(target)
    per_image_2d    = ("vmap", "vmask")
    per_instance_3d = ("masks", "energy_maps", "energy_masks")

    for key in per_image_2d:
        if key in out:
            out[key] = torch.roll(out[key], shift, dims=dim)

    for key in per_instance_3d:
        if key in out and out[key].shape[0] > 0:
            out[key] = torch.roll(out[key], shift, dims=dim)

    return out


def _flip_target_spatial(target: dict, img_w: int) -> dict:
    out             = dict(target)
    per_image_2d    = ("vmap", "vmask")
    per_instance_3d = ("masks", "energy_maps", "energy_masks")

    for key in per_image_2d:
        if key in out:
            out[key] = torch.flip(out[key], dims=[-1])

    for key in per_instance_3d:
        if key in out and out[key].shape[0] > 0:
            out[key] = torch.flip(out[key], dims=[-1])

    if out["boxes"].shape[0] > 0:
        boxes = out["boxes"].clone()

        x0_new = img_w - boxes[:, 2]
        x1_new = img_w - boxes[:, 0]

        boxes[:, 0] = x0_new
        boxes[:, 2] = x1_new

        zero_w = boxes[:, 0] >= boxes[:, 2]
        if zero_w.any():
            boxes[zero_w, 2] = boxes[zero_w, 0] + 1.0

        out["boxes"] = boxes

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Channel-swap label linkage helpers
# ─────────────────────────────────────────────────────────────────────────────
#
# Each FOA channel swap corresponds to a specific geometric transform on the
# equirectangular projection. The transform must be applied to BOTH the image
# tensor and the target's polygon-derived tensors (masks / energy_maps /
# vmap / boxes), so audio and labels stay consistent.
#
#   Y channel swap  (y  →  -y)  ↔  azimuth flip  (x' = IMG_W - x)
#   X channel swap  (x  →  -x)  ↔  180° azimuth rotation (x' = (x + W/2) mod W)
#   Z channel swap  (z  →  -z)  ↔  elevation flip (y' = IMG_H - y)
# ─────────────────────────────────────────────────────────────────────────────

def _mirror_target_elevation(target: dict, img_h: int) -> dict:
    """Mirror target masks / energy_maps / vmap / boxes along the elevation (y) axis."""
    out             = dict(target)
    per_image_2d    = ("vmap", "vmask")
    per_instance_3d = ("masks", "energy_maps", "energy_masks")

    for key in per_image_2d:
        if key in out:
            out[key] = torch.flip(out[key], dims=[-2])

    for key in per_instance_3d:
        if key in out and out[key].shape[0] > 0:
            out[key] = torch.flip(out[key], dims=[-2])

    if out["boxes"].shape[0] > 0:
        boxes = out["boxes"].clone()

        y0_new = img_h - boxes[:, 3]   # new y0 = IMG_H - old y1
        y1_new = img_h - boxes[:, 1]   # new y1 = IMG_H - old y0

        boxes[:, 1] = y0_new
        boxes[:, 3] = y1_new

        zero_h = boxes[:, 1] >= boxes[:, 3]
        if zero_h.any():
            boxes[zero_h, 3] = boxes[zero_h, 1] + 1.0

        out["boxes"] = boxes

    return out


def _roll_target_azimuth_180(target: dict, img_w: int) -> dict:
    """180° azimuth rotation on target: roll by IMG_W//2, with boundary handling."""
    shift = img_w // 2
    if shift == 0:
        return target
    target = _roll_target_spatial(target, shift, dim=-1)
    target = _split_boundary_instances(target, shift, img_w)
    target = _filter_empty_instances(target)
    return target


# ─────────────────────────────────────────────────────────────────────────────
# Main augmentor
# ─────────────────────────────────────────────────────────────────────────────

class SeldAugmentor:
    def __init__(
        self,
        img_w: int                   = 360,
        img_h: int                   = 180,
        n_acoustic: int              = 9,
        azimuth_rotate: bool         = True,
        hflip_prob: float            = 0.5,
        max_bands_masked: int        = 2,
        intensity_scale_range: tuple = (0.6, 1.4),  # unused in logic, kept for ABI compat
        acoustic_noise_std: float    = 0.015,
        rgb_jitter_prob: float       = 0.8,
        # ── Room reverberation (RIR) ──────────────────────────────────────
        rir_dir:    str              = None,
        rir_prob:   float            = 0.0,
        # ── Channel swaps with label linkage ──────────────────────────────
        swap_x_prob: float           = 0.0,
        swap_z_prob: float           = 0.0,
        # ── Environment noise (FSD50K etc.) ───────────────────────────────
        noise_dir:    str            = None,
        noise_prob:   float          = 0.0,
        snr_db_range: tuple          = (5.0, 20.0),
        # ── Time-domain gain jitter ───────────────────────────────────────
        gain_prob:      float        = 0.0,
        gain_db_range:  tuple        = (-6.0, 6.0),
        # ── SpecAugment on tensor (frequency-band mask) ────────────────────
        spec_freq_n_masks:    int    = 2,
        spec_freq_max_width:  int    = 2,
        # ── SpecAugment on audio (time mask, applied in acoustic_features) ─
        spec_time_n_masks:    int    = 2,
        spec_time_max_frac:   float  = 0.1,
    ):
        self.img_w                 = img_w
        self.img_h                 = img_h
        self.n_acoustic            = n_acoustic
        self.azimuth_rotate        = azimuth_rotate
        self.hflip_prob            = hflip_prob
        self.max_bands_masked      = max_bands_masked
        self.intensity_scale_range = intensity_scale_range
        self.acoustic_noise_std    = acoustic_noise_std
        self.rgb_jitter_prob       = rgb_jitter_prob
        self.swap_x_prob           = swap_x_prob
        self.swap_z_prob           = swap_z_prob
        self.spec_freq_n_masks    = spec_freq_n_masks
        self.spec_freq_max_width  = spec_freq_max_width
        self.spec_time_n_masks    = spec_time_n_masks
        self.spec_time_max_frac   = spec_time_max_frac

        # ── Audio-level augmentors (shared with AcousticFeatureExtractor) ─
        self.rir_convolver = RirConvolver(
            rir_dir = rir_dir, sr = 24000, prob = rir_prob,
        )
        self.noise_mixer = NoiseMixer(
            noise_dir     = noise_dir,
            sr            = 24000,
            prob          = noise_prob,
            snr_db_range  = snr_db_range,
        )
        self.gain_randomizer = GainRandomizer(
            prob          = gain_prob,
            gain_db_range = gain_db_range,
        )

    def __call__(self, image: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
        if self.azimuth_rotate:
            image, target = self._azimuth_rotate(image, target)

        # Y channel swap (FOA y → -y) ↔ azimuth flip. Mirror x-coords.
        if torch.rand(1).item() < self.hflip_prob:
            image, target = self._swap_y(image, target)

        # X channel swap (FOA x → -x) ↔ 180° azimuth rotation. Roll x by W/2.
        if self.swap_x_prob > 0.0 and torch.rand(1).item() < self.swap_x_prob:
            image, target = self._swap_x(image, target)

        # Z channel swap (FOA z → -z) ↔ elevation flip. Mirror y-coords.
        if self.swap_z_prob > 0.0 and torch.rand(1).item() < self.swap_z_prob:
            image, target = self._swap_z(image, target)

        if torch.rand(1).item() < self.rgb_jitter_prob:
            image = self._rgb_jitter(image)

        # SpecAugment: contiguous frequency-band masking on the tensor
        image = self._band_mask(image)
        # Optional additive Gaussian noise on the acoustic channels
        image = self._acoustic_noise(image)

        return image, target

    def _azimuth_rotate(self, image: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
        shift = int(torch.randint(0, self.img_w, (1,)).item())
        if shift == 0:
            return image, target

        image  = torch.roll(image,  shift, dims=-1)
        target = _roll_target_spatial(target, shift)
        target = _split_boundary_instances(target, shift, self.img_w)
        target = _filter_empty_instances(target)

        return image, target

    # ------------------------------------------------------------------
    # Channel-swap augmentations (each performs the audio-side swap and
    # the matching label-coord transform — this is the "label linkage").
    # ------------------------------------------------------------------

    def _hflip(self, image: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
        """Backward-compat alias for _swap_y."""
        return self._swap_y(image, target)

    def _swap_y(self, image: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
        """
        Y channel swap (FOA y → -y) ↔ azimuth flip (left↔right).
        Image: flip last dim (azimuth axis).
        Target: mirror x-coords of boxes, flip masks / energy_maps / vmap.
        """
        image  = torch.flip(image, dims=[-1])
        target = _flip_target_spatial(target, self.img_w)
        return image, target

    def _swap_x(self, image: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
        """
        X channel swap (FOA x → -x) ↔ 180° azimuth rotation (front↔back).
        Image: roll last dim by IMG_W // 2.
        Target: roll polygons by IMG_W // 2, split instances that wrap
        the IMG_W seam, drop the resulting empty fragments.
        """
        image  = torch.roll(image, self.img_w // 2, dims=-1)
        target = _roll_target_azimuth_180(target, self.img_w)
        return image, target

    def _swap_z(self, image: torch.Tensor, target: dict) -> tuple[torch.Tensor, dict]:
        """
        Z channel swap (FOA z → -z) ↔ elevation flip (up↔down).
        Image: flip second-to-last dim (elevation axis).
        Target: mirror y-coords of boxes, flip masks / energy_maps / vmap.
        """
        image  = torch.flip(image, dims=[-2])
        target = _mirror_target_elevation(target, self.img_h)
        return image, target

    # ------------------------------------------------------------------
    # SpecAugment — frequency-band (contiguous) mask
    # ------------------------------------------------------------------
    # Each mask is a contiguous range of acoustic bands (channels 3..11)
    # of width up to spec_freq_max_width.  We apply up to spec_freq_n_masks
    # such masks per call.  This is the "F-Mask" of SpecAugment, lifted
    # to the 9-band acoustic tensor (frequency axis = band index).

    def _band_mask(self, image: torch.Tensor) -> torch.Tensor:
        if self.n_acoustic == 0:
            return image
        if self.spec_freq_n_masks <= 0 or self.spec_freq_max_width <= 0:
            # Backward compat: fall back to old random-band behavior using
            # the legacy `max_bands_masked` knob.
            n_mask = int(torch.randint(0, self.max_bands_masked + 1, (1,)).item())
            if n_mask == 0:
                return image
            RGB_OFFSET   = 3
            band_indices = torch.randperm(self.n_acoustic)[:n_mask]
            image        = image.clone()
            for b in band_indices:
                image[RGB_OFFSET + int(b)] = 0.0
            return image

        image = image.clone()
        RGB_OFFSET = 3
        for _ in range(self.spec_freq_n_masks):
            w = int(torch.randint(1, self.spec_freq_max_width + 1, (1,)).item())
            s = int(torch.randint(0, max(self.n_acoustic - w, 0) + 1, (1,)).item())
            image[RGB_OFFSET + s: RGB_OFFSET + s + w] = 0.0
        return image

    # ------------------------------------------------------------------
    # Acoustic Gaussian noise
    # ------------------------------------------------------------------

    def _acoustic_noise(self, image: torch.Tensor) -> torch.Tensor:
        if self.n_acoustic == 0 or self.acoustic_noise_std <= 0.0:
            return image

        RGB_OFFSET = 3 
        image      = image.clone()
        noise      = torch.randn_like(image[RGB_OFFSET:]) * self.acoustic_noise_std
        
        # Only clamp to min=0.0. Do NOT decapitate the acoustic peaks with max=1.0!
        image[RGB_OFFSET:] = (image[RGB_OFFSET:] + noise).clamp(min=0.0)
        return image

    def _rgb_jitter(self, image: torch.Tensor) -> torch.Tensor:
        if image.shape[0] < 3:
            return image
            
        image = image.clone()
        rgb   = image[:3]
        
        rgb = TF.adjust_brightness(rgb, random.uniform(0.7, 1.3))
        rgb = TF.adjust_contrast(rgb,   random.uniform(0.7, 1.3))
        rgb = TF.adjust_saturation(rgb, random.uniform(0.8, 1.2))
        
        image[:3] = rgb.clamp(0.0, 1.0)
        
        return image
