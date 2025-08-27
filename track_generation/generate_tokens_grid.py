# -*- coding: utf-8 -*-
"""
    CODE FOR GENERATING TOKENS & MASKLETS USING SAM2
    - Robust to SAM2 v2.1 predictor outputs
    - ETA reporting
    - Post-batch cache/GC cleanup
    - OOM handling + retry
    - Optional Hydra overrides with safe fallback
    - Per-video checkpoint & resumable progress
    - Missing-file rescan to avoid gaps
    - Detailed logging + shape sanity checks
    - NEW: --skip_if_tokens_exist (skip whole video if any token .npy exists)

    Usage (example):
      nohup env PYTHONPATH=/root/SOLA:/root/SOLA/track_generation/sam2_repo:$PYTHONPATH \
      CUDA_VISIBLE_DEVICES=0 \
      python -u /root/SOLA/track_generation/generate_tokens_grid.py \
        --dataset mevis --data_type train \
        --bin_size 4 --batch_size 4 --miou_thresh 0.7 \
        --n_max_tracks 64 --pid 0 --n_pid 1 \
        --sam2_cfg configs/sam2.1/sam2.1_hiera_l.yaml \
        --sam2_ckpt sam2_repo/checkpoints/sam2.1_hiera_large.pt \
        --save_eta_every 5 \
        --retry_on_oom \
        --skip_if_tokens_exist \
        > /root/SOLA/track_generation/logs/generate_tokens_grid_$(date +%Y-%m-%d_%H-%M).log 2>&1 &

    Tips:
      export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb=128"
"""

import os
import sys
import json
import time
import math
import argparse
import traceback
import gc
from datetime import timedelta, datetime

import torch
import numpy as np

# Local imports (project)
# from track_generation import utils
# from track_generation import seg_utils

import utils
import seg_utils

# SAM2 builder
from sam2.build_sam import build_sam2_video_predictor


# =========================
# CLI / CONFIG
# =========================
def build_argparser():
    p = argparse.ArgumentParser(description="Generate SAM2 tokens & masklets (robust v2.1)")

    # Dataset
    p.add_argument("--dataset", type=str, default="mevis")
    p.add_argument("--data_type", type=str, default="train")

    # Generation params
    p.add_argument("--bin_size", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--miou_thresh", type=float, default=0.7)
    p.add_argument("--n_max_tracks", type=int, default=64,
                  help="Maximum number of tracks to generate per video")

    # Models
    p.add_argument("--sam2_cfg", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml")
    p.add_argument("--sam2_ckpt", type=str, default="sam2_repo/checkpoints/sam2.1_hiera_large.pt")

    # Options
    p.add_argument("--save_prec_rec_iou", action="store_true",
                   help="Compute precision/recall/IoU w.r.t. GT (train/valid_u)")
    p.add_argument("--pid", type=int, default=0, help="Index of current shard")
    p.add_argument("--n_pid", type=int, default=1, help="Total number of shards")
    p.add_argument("--force_hydra_overrides", action="store_true",
                   help="Try hydra overrides to force export of output_dict; will fallback on error")
    p.add_argument("--save_eta_every", type=int, default=10,
                   help="Print ETA every N prompts (0=disable)")
    p.add_argument("--retry_on_oom", action="store_true",
                   help="Retry current batch once with reduced temp usage on CUDA OOM")
    p.add_argument("--max_oom_retries", type=int, default=1)

    # Safety / debugging
    p.add_argument("--sanity_dump_first", action="store_true",
                   help="After first save, dump meta about token shapes for sanity")

    # NEW: Early skip if any token file already exists for a video
    p.add_argument("--skip_if_tokens_exist", action="store_true",
                   help="Skip a video entirely if any token .npy already exists for that video")

    return p


# =========================
# UTILS
# =========================
def log(msg: str):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}")
    sys.stdout.flush()


def fmt_eta(seconds: float) -> str:
    if seconds < 0:
        seconds = 0
    return str(timedelta(seconds=int(seconds)))


def human_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    v = float(n)
    while v >= 1024 and i < len(units) - 1:
        v /= 1024.0
        i += 1
    return f"{v:.1f} {units[i]}"


def empty_cuda_cache():
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def hard_cleanup(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    empty_cuda_cache()


def safe_makedirs(path: str):
    os.makedirs(path, exist_ok=True)


def list_sorted(path):
    try:
        xs = os.listdir(path)
    except FileNotFoundError:
        return []
    xs.sort()
    return xs


def time_s():
    return time.time()


def split_kv(iterable):
    """Helper for meta['videos'] items() which may be dict-like."""
    for k, v in iterable:
        yield k, v


# =========================
# TOKEN EXTRACTION (v2.1 safe)
# =========================
def extract_tokens_from_state(inference_state, prompt_ids, n_frames, device, default_dim=256):
    """
    Pull per-object tokens (aka obj_ptr/obj_ptrs/tokens/track_tokens) safely across SAM2 variants.
    Returns dict(pid) -> np.ndarray [T, D]
    """
    obj_id_to_idx = inference_state.get("obj_id_to_idx", {})
    out_per_obj   = inference_state.get("output_dict_per_obj", {})

    tokens = {pid: [None] * n_frames for pid in prompt_ids}
    token_dim_guess = {pid: None for pid in prompt_ids}

    for pid in prompt_ids:
        if pid not in obj_id_to_idx:
            continue
        obj_idx = obj_id_to_idx[pid]
        per_obj = out_per_obj.get(obj_idx, {})

        # Search both buckets; stop when first bucket yields content
        for bucket in ("cond_frame_outputs", "non_cond_frame_outputs"):
            frame_dict = per_obj.get(bucket, None)
            if not isinstance(frame_dict, dict) or len(frame_dict) == 0:
                continue

            for frame_idx, out_dict in frame_dict.items():
                if not isinstance(out_dict, dict):
                    continue

                token_arr = None
                for k in ("obj_ptr", "obj_ptrs", "tokens", "track_tokens"):
                    if k in out_dict and out_dict[k] is not None:
                        token_arr = out_dict[k]
                        break
                if token_arr is None:
                    continue

                if isinstance(token_arr, (list, tuple)):
                    token_tensor = token_arr[0] if len(token_arr) > 0 else None
                else:
                    token_tensor = token_arr
                if token_tensor is None:
                    continue

                # normalize to 1D
                if isinstance(token_tensor, torch.Tensor):
                    t = token_tensor.detach()
                    if t.ndim == 0:
                        t = t.unsqueeze(0)
                    elif t.ndim > 1:
                        t = t.reshape(-1)
                else:
                    t = torch.as_tensor(token_tensor)
                    if t.ndim == 0:
                        t = t.unsqueeze(0)
                    elif t.ndim > 1:
                        t = t.reshape(-1)

                tokens[pid][frame_idx] = t
                token_dim_guess[pid] = max(token_dim_guess[pid] or 0, t.numel())

            if any(x is not None for x in tokens[pid]):
                break

    # pad/trim & stack
    result = {}
    for pid in prompt_ids:
        dim = token_dim_guess[pid] if token_dim_guess[pid] else default_dim
        fixed = []
        for f in range(n_frames):
            t = tokens[pid][f]
            if t is None:
                t = torch.zeros(dim, device=device)
            else:
                if t.numel() < dim:
                    t = torch.cat([t, torch.zeros(dim - t.numel(), device=device)], dim=0)
                elif t.numel() > dim:
                    t = t[:dim]
            fixed.append(t)
        result[pid] = torch.stack(fixed, dim=0).cpu().numpy()
    return result


# =========================
# MAIN
# =========================
def main():
    args = build_argparser().parse_args()

    # DATASET / PATHS
    data_type_dict = {
        "mevis": ["train", "valid", "valid_u"],
        "ref-ytbvos": ["train", "valid", "test"],
        "ref-davis": ["train", "valid"],
    }
    assert args.data_type in data_type_dict[args.dataset], \
        f"DATA TYPE MUST BE IN {data_type_dict[args.dataset]}"

    data_dir_dict = {
        "mevis": "datasets/mevis",
        "ref-ytbvos": "datasets/ref-ytbvos",
        "ref-davis": "datasets/ref-davis",
    }
    data_dir = os.path.join(data_dir_dict[args.dataset], args.data_type)

    prompt_masks_dir = os.path.join("sam2_prompts/grid_prompts", args.dataset, args.data_type)
    sam2_output_dir = os.path.join("sam2_tracks/grid_tracks", args.dataset, args.data_type)
    safe_makedirs(os.path.join(sam2_output_dir, "sam2_masklets"))
    safe_makedirs(os.path.join(sam2_output_dir, "sam2_object_tokens"))

    # META
    if args.dataset == "mevis":
        with open(os.path.join(data_dir, "meta_expressions.json"), "r") as f:
            meta = json.load(f)
    else:
        with open(os.path.join(
            data_dir_dict[args.dataset], "meta_expressions", args.data_type, "meta_expressions.json"
        ), "r") as f:
            meta = json.load(f)

    # DEVICE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"using device: {device}")

    if device.type == "cuda":
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    # SAM2 VIDEO PREDICTOR (safe build, with optional override)
    predictor = None
    if args.force_hydra_overrides:
        try:
            log("Trying predictor build with hydra overrides (may fail on some versions)...")
            predictor = build_sam2_video_predictor(
                args.sam2_cfg, args.sam2_ckpt, device=device,
                hydra_overrides_extra=[
                    "++video_predictor.save_results=true",
                    "++video_predictor.cache_outputs=true",
                    "++inference.save_output_dict=true",
                ],
            )
            log("Hydra override build: OK")
        except Exception as e:
            log(f"Hydra override failed ({type(e).__name__}: {e}); fallback to default build.")
            predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device)
    else:
        predictor = build_sam2_video_predictor(args.sam2_cfg, args.sam2_ckpt, device=device)

    # GT (optional)
    if args.save_prec_rec_iou:
        if args.dataset == "mevis":
            assert args.data_type in ["valid_u", "train"], "DATA TYPE MUST BE valid_u OR train"
            with open(os.path.join(data_dir, "mask_dict.json"), "r") as f:
                mask_dict = json.load(f)
            log(f"N ANNO: {len(mask_dict)}")
        else:
            assert args.data_type == "train", "DATA TYPE MUST BE train"

    # RUNTIME INFO (global across videos)
    runtime_info = {}
    sanity_dumped = False

    # Iterate videos
    total_videos = len(meta['videos'])
    for video_index, (video_id, _) in enumerate(meta['videos'].items()):
        if video_index % args.n_pid != args.pid:
            continue

        v_t0 = time_s()

        # Output dirs
        masklets_dir = os.path.join(sam2_output_dir, "sam2_masklets", video_id)
        tokens_dir   = os.path.join(sam2_output_dir, "sam2_object_tokens", video_id)

        # >>> NEW: early skip if any tokens already exist for this video
        if args.skip_if_tokens_exist and os.path.isdir(tokens_dir):
            existing_npys_quick = [fn for fn in list_sorted(tokens_dir) if fn.endswith(".npy")]
            if len(existing_npys_quick) > 0:
                log(f"[SKIP] {video_id}: found {len(existing_npys_quick)} token files in {tokens_dir}; skipping video.")
                # Record minimal runtime info for traceability
                try_tracked_ids = sorted(
                    int(os.path.splitext(fn)[0]) for fn in existing_npys_quick if fn[:-4].isdigit()
                )
                runtime_info[video_id] = {
                    'time': 0.0,
                    'n_frames': None,
                    'n_tracked': len(existing_npys_quick),
                    'n_filtered': None,
                    'n_not_used': None,
                    'n_total': None,
                    'batch_size': args.batch_size,
                    'not_used_prompt_ids': [],
                    'tracked_prompt_ids': try_tracked_ids,
                    'filtered_prompt_ids': [],
                    'not_tracked_prompt_ids': [],
                    'skipped': True,
                    'skip_reason': 'tokens_exist'
                }
                # Persist runtime_info incrementally
                ri_path = os.path.join(sam2_output_dir, f"runtime_info_{args.bin_size}.json")
                try:
                    with open(ri_path, "w") as f:
                        json.dump(runtime_info, f, indent=4)
                except Exception as e:
                    log(f"[WARN] failed to write {ri_path}: {e}")
                continue
        # <<< END NEW

        safe_makedirs(masklets_dir)
        safe_makedirs(tokens_dir)

        # Frames
        frame_dir = os.path.join(data_dir, "JPEGImages", video_id)
        frames = list_sorted(frame_dir)
        n_frames = len(frames)
        if n_frames == 0:
            log(f"[WARN] no frames under {frame_dir}, skip")
            continue

        # Prompt masks meta
        prompt_json_path = os.path.join(prompt_masks_dir, f"{video_id}.json")
        if not os.path.isfile(prompt_json_path):
            log(f"[WARN] missing prompt json: {prompt_json_path}, skip")
            continue
        with open(prompt_json_path, "r") as f:
            prompt_meta = json.load(f)

        assert video_id == prompt_meta['video_id'], \
            f"VIDEO ID MISMATCH: {video_id} != {prompt_meta['video_id']}"
        assert args.bin_size % prompt_meta['bin_size'] == 0, \
            f"BIN SIZE MISMATCH: {args.bin_size} != {prompt_meta['bin_size']}"

        prompt_mask_infos = prompt_meta['prompt_masks']
        n_prompt_total = len(prompt_mask_infos)

        # Status init + resume scan (if files already exist)
        n_not_used = 0
        existing_npys = set(int(os.path.splitext(fn)[0]) for fn in list_sorted(tokens_dir) if fn.endswith(".npy"))
        for info in prompt_mask_infos:
            info['segmentation'] = seg_utils.decode_rle_mask(info['segmentation'])
            pid = int(info['prompt_id'])
            if info['frame_idx'] % args.bin_size != 0:
                info['status'] = 3  # not used
                n_not_used += 1
            else:
                # if already saved, mark as tracked to skip
                if pid in existing_npys:
                    info['status'] = 1
                else:
                    info['status'] = 0

        # Build GT masklets if needed
        if args.save_prec_rec_iou:
            if args.dataset == "mevis":
                gt_masklets = seg_utils.get_masklets(video_id, meta, mask_dict)
                gt_masklets = {gid: seg_utils.reshape_masklet(gt_masklets[gid]) for gid in gt_masklets}
            else:
                gt_masklets = seg_utils.get_masklets_ytbvos(
                    masklet_dir=os.path.join(data_dir, "Annotations", video_id), reshape=True
                )
        else:
            gt_masklets = None

        # Init predictor state (turn on offload to reduce VRAM)
        log(f"Init state: {video_id} ({video_index+1}/{total_videos})")
        inference_state = predictor.init_state(
            video_path=frame_dir,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )

        # Progress bookkeeping
        n_tracked = sum(1 for x in prompt_mask_infos if x['status'] == 1)
        n_filtered = 0
        n_iter = 0

        # For ETA: only count usable & not-yet-saved prompts
        usable_total = min(
            sum(1 for p in prompt_mask_infos if p['status'] != 3),
            args.n_max_tracks
        )
        already_done = sum(1 for p in prompt_mask_infos if p['status'] == 1)
        completed_prompts = already_done
        video_t0 = time_s()
        last_eta_print = 0

        # Main loop across batches
        oom_retries_left = args.max_oom_retries if args.retry_on_oom else 0

        while True:
            if n_tracked >= args.n_max_tracks:
                break

            # Build one batch from same frame
            batched = {'frame_idx': None, 'prompt_infos': []}
            # Consistency check
            n_tracked_now = sum(1 for x in prompt_mask_infos if x['status'] == 1)
            assert n_tracked_now == n_tracked, f"TRACKED mismatch {n_tracked_now} != {n_tracked}"

            for info in prompt_mask_infos:
                if info['status'] > 0:
                    continue
                if batched['frame_idx'] is None:
                    batched['frame_idx'] = info['frame_idx']
                    batched['prompt_infos'].append(info)
                    info['status'] = 1  # mark as being processed
                else:
                    if info['frame_idx'] == batched['frame_idx']:
                        batched['prompt_infos'].append(info)
                        info['status'] = 1
                    else:
                        continue

                if n_frames > 200:
                    if len(batched['prompt_infos']) >= 2 or n_tracked + len(batched['prompt_infos']) >= args.n_max_tracks:
                        break
                else:
                    if len(batched['prompt_infos']) >= args.batch_size or n_tracked + len(batched['prompt_infos']) >= args.n_max_tracks:
                        break

            if batched['frame_idx'] is None or len(batched['prompt_infos']) == 0:
                break

            n_iter += 1
            frame_idx = int(batched['frame_idx'])
            ids_in_batch = [int(x['prompt_id']) for x in batched['prompt_infos']]
            log(f"VIDEO {video_id} [{video_index + 1:03d}/{total_videos}] | FRAME {frame_idx:3d}")
            log(f"TOTAL [{n_not_used + n_tracked + n_filtered}/{n_prompt_total}] "
                f"| NOT USED [{n_not_used}/{n_prompt_total}] | TRACKED [{n_tracked}/{n_prompt_total}] | FILTERED [{n_filtered}/{n_prompt_total}]")
            log(f"ITER {n_iter:03d} | BATCH -> {ids_in_batch}")

            # Skip batch if all are already saved (resume)
            all_exist = True
            for pid in ids_in_batch:
                if pid not in existing_npys:
                    all_exist = False
                    break
            if all_exist:
                completed_prompts += len(ids_in_batch)
                n_tracked += len(ids_in_batch)
                # ETA print
                if args.save_eta_every > 0 and (completed_prompts - last_eta_print) >= args.save_eta_every:
                    elapsed = time_s() - video_t0
                    avg_per = elapsed / max(completed_prompts, 1)
                    remain = max(usable_total - completed_prompts, 0)
                    eta = fmt_eta(avg_per * remain)
                    log(f"[RESUME] {completed_prompts}/{usable_total} prompts | elapsed {elapsed:.1f}s | ETA {eta}")
                    last_eta_print = completed_prompts
                continue

            # State reset (same inference_state)
            predictor.reset_state(inference_state)

            # Prepare containers
            pred_output = {
                'prompt_ids': [],
                'masklets': {},
                'tokens': {},
            }

            for info in batched['prompt_infos']:
                pid = int(info['prompt_id'])
                pred_output['prompt_ids'].append(pid)
                pred_output['masklets'][pid] = [None] * n_frames

            # =========================
            # RUN (with OOM retry)
            # =========================
            def run_one_batch():
                # Seed
                for info in batched['prompt_infos']:
                    pid = int(info['prompt_id'])
                    prompt_mask = info['segmentation']
                    out_fidx, out_obj_ids, out_mask_logits = predictor.add_new_mask(
                        inference_state=inference_state,
                        frame_idx=frame_idx,
                        obj_id=pid,
                        mask=prompt_mask,
                    )
                    pred_output['masklets'][pid][out_fidx] = (out_mask_logits > 0.0).float()

                # Propagate
                for out_fidx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state):
                    for pidx, pid in enumerate(pred_output['prompt_ids']):
                        pred_output['masklets'][pid][out_fidx] = (out_mask_logits[pidx] > 0.0).float()
                for out_fidx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state, reverse=True):
                    for pidx, pid in enumerate(pred_output['prompt_ids']):
                        pred_output['masklets'][pid][out_fidx] = (out_mask_logits[pidx] > 0.0).float()

                # Stack masklets
                for pid in pred_output['prompt_ids']:
                    pred_output['masklets'][pid] = torch.cat(pred_output['masklets'][pid], dim=0)

                # Tokens
                pred_output['tokens'] = extract_tokens_from_state(
                    inference_state, pred_output['prompt_ids'], n_frames, device, default_dim=256
                )

            try:
                run_one_batch()
            except torch.OutOfMemoryError as e:
                log("[OOM] CUDA out of memory during batch; cleaning cache...")
                hard_cleanup()
                if oom_retries_left > 0:
                    oom_retries_left -= 1
                    log(f"[OOM] retrying batch once (retries left: {oom_retries_left})...")
                    try:
                        run_one_batch()
                    except Exception as e2:
                        log(f"[OOM] retry failed: {type(e2).__name__}: {e2}")
                        raise
                else:
                    raise
            except Exception as e:
                log(f"[ERROR] during propagation: {type(e).__name__}: {e}")
                traceback.print_exc()
                # mark these prompts as untracked again to avoid dead status=1 without files
                for info in batched['prompt_infos']:
                    if int(info['prompt_id']) not in existing_npys:
                        info['status'] = 0
                # continue to next batch
                continue

            # =========================
            # Resize / Metrics / Filter
            # =========================
            pred_output['masklets'] = {
                pid: seg_utils.reshape_masklet(pred_output['masklets'][pid])
                for pid in pred_output['prompt_ids']
            }

            pred_masklet_infos = {
                pid: {
                    "anno_id": pid,
                    "rle": seg_utils.encode_rle_masklet_torch(pred_output['masklets'][pid]),
                    "prompt_type": "SAM2 AMG MASK",
                }
                for pid in pred_output['prompt_ids']
            }

            if args.save_prec_rec_iou and gt_masklets is not None:
                for pid in pred_output['prompt_ids']:
                    pred_masklet_infos[pid]["precision"] = {}
                    pred_masklet_infos[pid]["recall"] = {}
                    pred_masklet_infos[pid]["iou"] = {}
                    for gt_anno_id, gt_m in gt_masklets.items():
                        precision, recall, iou = utils.compute_mask_metrics(
                            pred_masks=pred_output['masklets'][pid],
                            gt_masks=gt_m.to(device),
                        )
                        pred_masklet_infos[pid]["precision"][gt_anno_id] = precision.squeeze().item()
                        pred_masklet_infos[pid]["recall"][gt_anno_id] = recall.squeeze().item()
                        pred_masklet_infos[pid]["iou"][gt_anno_id] = iou.squeeze().item()

            # iou-filter
            for pid in pred_output['prompt_ids']:
                for info in prompt_mask_infos:
                    if info['status'] > 0:
                        continue
                    pred_mask = pred_output['masklets'][pid][info['frame_idx']].to(device)
                    h, w = pred_mask.shape
                    prompt_mask = torch.from_numpy(info['segmentation']).float().to(device)
                    prompt_mask = torch.nn.functional.interpolate(
                        prompt_mask.unsqueeze(0).unsqueeze(0), size=(h, w), mode='nearest'
                    ).squeeze(0).squeeze(0)
                    iou = seg_utils.compute_mask_iou(pred_mask, prompt_mask)
                    if iou > args.miou_thresh:
                        info['status'] = 2
                        info['filtered_by'] = pid
                        info['filtered_iou'] = iou
                        n_filtered += 1

            # =========================
            # SAVE
            # =========================
            safe_makedirs(tokens_dir)
            safe_makedirs(masklets_dir)

            for pid in pred_output['prompt_ids']:
                json_path = os.path.join(masklets_dir, f"{pid:05d}.json")
                npy_path  = os.path.join(tokens_dir,   f"{pid:05d}.npy")

                # Avoid re-writing if exists (resume)
                if not os.path.isfile(json_path):
                    with open(json_path, "w") as f:
                        json.dump(pred_masklet_infos[pid], f, indent=4)
                else:
                    # Optional: validate minimal fields exist
                    pass

                np.save(npy_path, pred_output['tokens'][pid])
                log(f"[SAVE] tokens -> {npy_path}  shape={pred_output['tokens'][pid].shape}")

                # Update resume bookkeeping
                existing_npys.add(pid)

                if args.sanity_dump_first and not sanity_dumped:
                    a = pred_output['tokens'][pid]
                    nnz = int(np.count_nonzero(a))
                    log(f"[SANITY] pid={pid} tokens shape={a.shape} total_nonzeros={nnz}")
                    sanity_dumped = True

            # Progress / ETA
            saved_now = len(pred_output['prompt_ids'])
            n_tracked += saved_now
            completed_prompts += saved_now

            if args.save_eta_every > 0 and (completed_prompts - last_eta_print) >= args.save_eta_every:
                elapsed = time_s() - video_t0
                avg_per = elapsed / max(completed_prompts, 1)
                remain = max(usable_total - completed_prompts, 0)
                eta = fmt_eta(avg_per * remain)
                log(f"[PROGRESS] {completed_prompts}/{usable_total} prompts | elapsed {elapsed:.1f}s | ETA {eta}")
                last_eta_print = completed_prompts

            # Cleanup after batch
            hard_cleanup(pred_output)

        # /while batches

        # Video summary
        log("=" * 100)
        log(f"VIDEO {video_id} DONE | ELAPSED TIME: {time_s() - v_t0:.2f} SEC")
        log(f"TOTAL [{n_not_used + n_tracked + n_filtered}/{n_prompt_total}] | "
            f"NOT USED [{n_not_used}/{n_prompt_total}] | "
            f"TRACKED [{n_tracked}/{n_prompt_total}] | "
            f"FILTERED [{n_filtered}/{n_prompt_total}]")
        log("=" * 100)

        not_used_ids = [int(p['prompt_id']) for p in prompt_mask_infos if p['status'] == 3]
        tracked_ids  = [int(p['prompt_id']) for p in prompt_mask_infos if p['status'] == 1]
        filtered_ids = [int(p['prompt_id']) for p in prompt_mask_infos if p['status'] == 2]
        not_tracked_ids = [int(p['prompt_id']) for p in prompt_mask_infos if p['status'] == 0]
        if len(tracked_ids) < args.n_max_tracks:
            assert len(not_tracked_ids) == 0, f"NOT TRACKED PROMPT MASKS: {not_tracked_ids}"

        runtime_info[video_id] = {
            'time': time_s() - v_t0,
            'n_frames': n_frames,
            'n_tracked': n_tracked,
            'n_filtered': n_filtered,
            'n_not_used': n_not_used,
            'n_total': n_prompt_total,
            'batch_size': args.batch_size,
            'not_used_prompt_ids': not_used_ids,
            'tracked_prompt_ids': tracked_ids,
            'filtered_prompt_ids': filtered_ids,
            'not_tracked_prompt_ids': not_tracked_ids,
        }

        # Persist runtime_info after each video (safer if interrupted)
        ri_path = os.path.join(sam2_output_dir, f"runtime_info_{args.bin_size}.json")
        try:
            with open(ri_path, "w") as f:
                json.dump(runtime_info, f, indent=4)
        except Exception as e:
            log(f"[WARN] failed to write {ri_path}: {e}")

        # Extra cleanup between videos
        hard_cleanup(inference_state)

    # Final write (again)
    ri_path = os.path.join(sam2_output_dir, f"runtime_info_{args.bin_size}.json")
    try:
        with open(ri_path, "w") as f:
            json.dump(runtime_info, f, indent=4)
    except Exception as e:
        log(f"[WARN] failed final write {ri_path}: {e}")

    log("ALL DONE.")


if __name__ == "__main__":
    main()