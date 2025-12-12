import os
import time
import multiprocessing as mp

import cv2
import numpy as np
import torch
from tqdm import tqdm
from timm.models.layers import to_2tuple

from engine.logger import get_logger
from utils.pyt_utils import ensure_dir, link_file, load_model
from utils.transforms import normalize, pad_image_to_shape

logger = get_logger()


class Evaluator(object):
    def __init__(
        self,
        dataset,
        class_num,
        norm_mean,
        norm_std,
        network,
        multi_scales,
        is_flip,
        devices,
        verbose=False,
        save_path=None,
        show_image=False,
    ):
        self.eval_time = 0
        self.dataset = dataset
        self.ndata = self.dataset.get_length()
        self.class_num = class_num
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.multi_scales = multi_scales
        self.is_flip = is_flip
        self.network = network
        self.devices = devices

        # Expose the network for external Params/FLOPs queries.
        self.net = network

        self.context = mp.get_context("spawn")
        self.val_func = None
        self.results_queue = self.context.Queue(self.ndata)

        self.verbose = verbose
        self.save_path = save_path
        if save_path is not None:
            ensure_dir(save_path)
        self.show_image = show_image

        # Forward-only timing (model forward pass only)
        self._warmup_steps = 5
        self._warmup_left = self._warmup_steps
        self._count_forward_enabled = False
        self.lat_fwd_ms_sum = 0.0
        self.fwd_img_count = 0
        self.eval_wall_ms = 0.0
        self._fwd_calls_total = 0
        self._fwd_calls_this_img = 0

        # AMP switch (disabled by default; set EVAL_AMP=1 to enable)
        self._use_amp = (os.environ.get("EVAL_AMP", "0") == "1")
        self._amp_dtype = torch.float16  # Switch to torch.bfloat16 if needed.

        # CUDA event timing
        self._use_cuda_event = True
        self._evt_start = None
        self._evt_end = None

        self._bound_device = None

        # X modality channel adaptation (probe once and reuse)
        self._x_inferred_3ch = None  # None=not probed; True=needs 3ch; False=1ch is sufficient

    # ---------- Internal utilities ----------

    def _begin_image(self):
        if self._warmup_left > 0:
            self._count_forward_enabled = False
            self._warmup_left -= 1
            if self._warmup_left == 0 and torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass
        else:
            self._count_forward_enabled = True

        self._fwd_calls_this_img = 0

    def _end_image(self):
        if self._count_forward_enabled:
            self.fwd_img_count += 1
            self._fwd_calls_total += self._fwd_calls_this_img

    def _reset_timing(self):
        self._warmup_left = self._warmup_steps
        self._count_forward_enabled = False
        self.lat_fwd_ms_sum = 0.0
        self.fwd_img_count = 0
        self.eval_wall_ms = 0.0
        self._fwd_calls_total = 0
        self._fwd_calls_this_img = 0

    def _probe_x_channels(self, device):
        """
        Probe X-branch expected channels once: try 1-channel first; if that fails, try 3-channel.
        The inferred rule is then used to expand channels during preprocessing when necessary.
        """
        if self._x_inferred_3ch is not None:
            return

        try:
            self.val_func.eval()
            dummy_img = torch.randn(1, 3, 64, 64, device=device)

            x1 = torch.randn(1, 1, 64, 64, device=device)
            with torch.no_grad():
                _ = self.val_func(dummy_img, x1)

            self._x_inferred_3ch = False
            logger.info("[Probe] X modality expected channels: 1")
        except Exception:
            try:
                x3 = torch.randn(1, 3, 64, 64, device=device)
                with torch.no_grad():
                    _ = self.val_func(dummy_img, x3)

                self._x_inferred_3ch = True
                logger.info("[Probe] X modality expected channels: 3")
            except Exception:
                self._x_inferred_3ch = False
                logger.warning("[Probe] Failed to infer X channels robustly; fallback to 1-channel.")

    # ---------- FLOPs profiling (minimal-change stable version) ----------

    def profile_flops(self, net, H, W, x_ch=None):
        """
        Return FLOPs (G).
        - Prefer the runtime-probed X channel rule (_x_inferred_3ch)
        - If not probed yet, perform a conservative CPU-side probe once
        - Dummy input order is fixed as (img, x)
        """
        import copy

        if getattr(self, "_x_inferred_3ch", None) is True:
            x_ch_eff = 3
        elif getattr(self, "_x_inferred_3ch", None) is False:
            x_ch_eff = 1
        else:
            x_ch_eff = 1
            try:
                net_probe = copy.deepcopy(net).cpu().eval()
                img_probe = torch.randn(1, 3, 32, 32)
                with torch.no_grad():
                    _ = net_probe(img_probe, torch.randn(1, 1, 32, 32))
                x_ch_eff = 1
            except Exception:
                try:
                    net_probe = copy.deepcopy(net).cpu().eval()
                    img_probe = torch.randn(1, 3, 32, 32)
                    with torch.no_grad():
                        _ = net_probe(img_probe, torch.randn(1, 3, 32, 32))
                    x_ch_eff = 3
                except Exception:
                    x_ch_eff = 1

        flops_g = -1.0
        try:
            from thop import profile as thop_profile

            net_cpu = copy.deepcopy(net).cpu().eval()
            dummy_img = torch.randn(1, 3, H, W)
            dummy_x = torch.randn(1, x_ch_eff, H, W)
            macs, _ = thop_profile(net_cpu, inputs=(dummy_img, dummy_x), verbose=False)
            flops_g = float(macs) / 1e9
        except Exception as e1:
            try:
                from fvcore.nn import FlopCountAnalysis

                net_cpu = copy.deepcopy(net).cpu().eval()
                dummy_img = torch.randn(1, 3, H, W)
                dummy_x = torch.randn(1, x_ch_eff, H, W)
                flops = FlopCountAnalysis(net_cpu, (dummy_img, dummy_x)).total()
                flops_g = float(flops) / 1e9
            except Exception as e2:
                logger.warning(f"WRN FLOPs profiling failed. thop_err={e1} | fvcore_err={e2}")
        return flops_g

    # ---------- Main entry ----------

    def run(self, model_path=None, model_indice="last", log_file=None, log_file_link=None, ckpt_path=None):
        """
        Added ckpt_path:
        - If ckpt_path is provided, load that checkpoint file directly.
        - Otherwise, keep the original logic: model_path + model_indice -> epoch-xxx.pth / last.pth.
        """
        if ckpt_path is not None:
            models = [ckpt_path]
        else:
            if ".pth" in str(model_indice):
                models = [model_indice]
            elif "-" in str(model_indice):
                start_epoch = int(str(model_indice).split("-")[0])
                end_epoch = str(model_indice).split("-")[1]

                models = os.listdir(model_path)
                if "epoch-last.pth" in models:
                    models.remove("epoch-last.pth")
                sorted_models = [None] * len(models)
                model_idx = [0] * len(models)

                for idx, m in enumerate(models):
                    num = m.split(".")[0].split("-")[1]
                    model_idx[idx] = num
                    sorted_models[idx] = m
                model_idx = np.array([int(i) for i in model_idx])

                down_bound = model_idx >= start_epoch
                up_bound = [True] * len(sorted_models)
                if end_epoch:
                    end_epoch = int(end_epoch)
                    assert start_epoch < end_epoch
                    up_bound = model_idx <= end_epoch
                bound = up_bound * down_bound
                model_slice = np.array(sorted_models)[bound]
                models = [os.path.join(model_path, model) for model in model_slice]
            else:
                if os.path.exists(model_path or ""):
                    models = [os.path.join(model_path, f"epoch-{model_indice}.pth")]
                else:
                    models = [None]

        results = open(log_file, "a") if log_file is not None else None
        if log_file and log_file_link:
            link_file(log_file, log_file_link)

        for model in models:
            logger.info("Load Model: %s" % model)
            self.val_func = load_model(self.network, model)
            self._reset_timing()

            if len(self.devices) == 1:
                result_line = self.single_process_evalutation()
            else:
                logger.warning(
                    "Multi-GPU eval: forward-only timing is not aggregated across processes; "
                    "only the wall-clock evaluation time is reported."
                )
                result_line = self.multi_process_evaluation()

            avg_lat_fwd_ms = (self.lat_fwd_ms_sum / max(1, self.fwd_img_count)) if self.lat_fwd_ms_sum > 0 else 0.0
            fps_fwd = (
                self.fwd_img_count / max(1e-9, self.lat_fwd_ms_sum / 1000.0)
                if self.lat_fwd_ms_sum > 0
                else 0.0
            )
            avg_eval_ms = self.eval_wall_ms / max(1, self.ndata)
            fps_eval = (self.ndata / max(1e-9, self.eval_wall_ms / 1000.0)) if self.eval_wall_ms > 0 else 0.0
            avg_calls = (
                self._fwd_calls_total / max(1, self.fwd_img_count) if self.fwd_img_count > 0 else 0.0
            )

            speed_line = (
                f"[CUDA-Event] FPS_fwd: {fps_fwd:.2f} | LAT_fwd(ms): {avg_lat_fwd_ms:.2f}  "
                f"||  [Eval-Wall] (ref) FPS_eval: {fps_eval:.2f} | (ref) LAT_eval(ms): {avg_eval_ms:.2f}  "
                f"||  Avg forward calls / image: {avg_calls:.2f}"
            )

            if results is not None:
                results.write("Model: " + str(model) + "\n")
                results.write(result_line.strip() + "\n")
                results.write(speed_line + "\n\n")
                results.flush()

            logger.info(speed_line)

        if results is not None:
            results.close()

    def single_process_evalutation(self):
        start_eval_time = time.perf_counter()
        torch.backends.cudnn.benchmark = True
        if torch.cuda.is_available():
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        dev = torch.device(f"cuda:{self.devices[0]}") if torch.cuda.is_available() else torch.device("cpu")
        self.val_func = self.val_func.to(dev).eval()
        self._bound_device = dev

        self._probe_x_channels(dev)

        logger.info("GPU %s handle %d data." % (self.devices[0], self.ndata))
        all_results = []
        for idx in tqdm(range(self.ndata)):
            dd = self.dataset[idx]
            t_eval0 = time.time()
            self._begin_image()

            results_dict = self.func_per_iteration(dd, self.devices[0])

            self.eval_wall_ms += (time.time() - t_eval0) * 1000.0
            self._end_image()
            all_results.append(results_dict)

        result_line = self.compute_metric(all_results)
        logger.info("Evaluation Elapsed Time: %.2fs" % (time.perf_counter() - start_eval_time))
        return result_line

    def multi_process_evaluation(self):
        start_eval_time = time.perf_counter()
        nr_devices = len(self.devices)
        stride = int(np.ceil(self.ndata / nr_devices))

        procs = []
        for d in range(nr_devices):
            e_record = min((d + 1) * stride, self.ndata)
            shred_list = list(range(d * stride, e_record))
            device = self.devices[d]
            logger.info("GPU %s handle %d data." % (device, len(shred_list)))
            p = self.context.Process(target=self.worker, args=(shred_list, device))
            procs.append(p)

        for p in procs:
            p.start()

        all_results = []
        for _ in tqdm(range(self.ndata)):
            t = self.results_queue.get()
            all_results.append(t)
            if self.verbose:
                self.compute_metric(all_results)

        for p in procs:
            p.join()

        result_line = self.compute_metric(all_results)
        logger.info("Evaluation Elapsed Time: %.2fs" % (time.perf_counter() - start_eval_time))
        return result_line

    def worker(self, shred_list, device):
        start_load_time = time.time()
        dev = torch.device(f"cuda:{device}") if torch.cuda.is_available() else torch.device("cpu")
        self.val_func = self.val_func.to(dev).eval()
        self._bound_device = dev

        self._probe_x_channels(dev)

        logger.info("Load Model on Device %d: %.2fs" % (device, time.time() - start_load_time))
        for idx in shred_list:
            dd = self.dataset[idx]
            results_dict = self.func_per_iteration(dd, device)
            self.results_queue.put(results_dict)

    # ---------- Methods to be implemented by subclasses ----------

    def func_per_iteration(self, data, device):
        raise NotImplementedError

    def compute_metric(self, results):
        raise NotImplementedError

    # ---------- RGB-only ----------

    def whole_eval(self, img, output_size, device=None):
        processed_pred = np.zeros((output_size[0], output_size[1], self.class_num))
        for s in self.multi_scales:
            scaled_img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            scaled_img = self.process_image(scaled_img, None)
            pred = self.val_func_process(scaled_img, device)
            pred = pred.permute(1, 2, 0)
            processed_pred += cv2.resize(
                pred.cpu().numpy(),
                (output_size[1], output_size[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        pred = processed_pred.argmax(2)
        return pred

    def sliding_eval(self, img, crop_size, stride_rate, device=None):
        ori_rows, ori_cols, _ = img.shape
        processed_pred = np.zeros((ori_rows, ori_cols, self.class_num))
        for s in self.multi_scales:
            img_scale = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            processed_pred += self.scale_process(img_scale, (ori_rows, ori_cols), crop_size, stride_rate, device)
        pred = processed_pred.argmax(2)
        return pred

    def scale_process(self, img, ori_shape, crop_size, stride_rate, device=None):
        new_rows, new_cols, _ = img.shape
        long_size = new_cols if new_cols > new_rows else new_rows
        if long_size <= crop_size:
            input_data, margin = self.process_image(img, crop_size)
            score = self.val_func_process(input_data, device)
            score = score[:, margin[0] : (score.shape[1] - margin[1]), margin[2] : (score.shape[2] - margin[3])]
        else:
            stride = int(np.ceil(crop_size * stride_rate))
            img_pad, margin = pad_image_to_shape(img, crop_size, cv2.BORDER_CONSTANT, value=0)
            pad_rows = img_pad.shape[0]
            pad_cols = img_pad.shape[1]
            r_grid = int(np.ceil((pad_rows - crop_size) / stride)) + 1
            c_grid = int(np.ceil((pad_cols - crop_size) / stride)) + 1
            data_scale = torch.zeros(self.class_num, pad_rows, pad_cols).cuda(device)
            count_scale = torch.zeros(self.class_num, pad_rows, pad_cols).cuda(device)

            for grid_yidx in range(r_grid):
                for grid_xidx in range(c_grid):
                    s_x = grid_xidx * stride
                    s_y = grid_yidx * stride
                    e_x = min(s_x + crop_size, pad_cols)
                    e_y = min(s_y + crop_size, pad_rows)
                    s_x = e_x - crop_size
                    s_y = e_y - crop_size
                    img_sub = img_pad[s_y:e_y, s_x:e_x, :]
                    count_scale[:, s_y:e_y, s_x:e_x] += 1

                    input_data, tmargin = self.process_image(img_sub, crop_size)
                    temp_score = self.val_func_process(input_data, device)
                    temp_score = temp_score[
                        :,
                        tmargin[0] : (temp_score.shape[1] - tmargin[1]),
                        tmargin[2] : (temp_score.shape[2] - tmargin[3]),
                    ]
                    data_scale[:, s_y:e_y, s_x:e_x] += temp_score

            score = data_scale
            score = score[:, margin[0] : (score.shape[1] - margin[1]), margin[2] : (score.shape[2] - margin[3])]

        score = score.permute(1, 2, 0)
        data_output = cv2.resize(score.cpu().numpy(), (ori_shape[1], ori_shape[0]), interpolation=cv2.INTER_LINEAR)
        return data_output

    def val_func_process(self, input_data, device=None):
        input_data = np.ascontiguousarray(input_data[None, :, :, :], dtype=np.float32)
        input_data = torch.FloatTensor(input_data).cuda(device)

        with torch.cuda.device(input_data.get_device()):
            with torch.no_grad():
                if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                    self._evt_start = torch.cuda.Event(enable_timing=True)
                    self._evt_end = torch.cuda.Event(enable_timing=True)
                    self._evt_start.record()

                if self._use_amp:
                    with torch.autocast(device_type="cuda", dtype=self._amp_dtype):
                        score = self.val_func(input_data)
                else:
                    score = self.val_func(input_data)

                self._fwd_calls_this_img += 1
                score = score[0]

                if self.is_flip:
                    input_data_flip = input_data.flip(-1)
                    if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                        self._evt_end.record()
                        torch.cuda.synchronize()
                        self.lat_fwd_ms_sum += float(self._evt_start.elapsed_time(self._evt_end))
                        self._evt_start.record()

                    if self._use_amp:
                        with torch.autocast(device_type="cuda", dtype=self._amp_dtype):
                            score_flip = self.val_func(input_data_flip)
                    else:
                        score_flip = self.val_func(input_data_flip)

                    self._fwd_calls_this_img += 1
                    score_flip = score_flip[0]

                    if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                        self._evt_end.record()
                        torch.cuda.synchronize()
                        self.lat_fwd_ms_sum += float(self._evt_start.elapsed_time(self._evt_end))

                    score += score_flip.flip(-1)
                else:
                    if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                        self._evt_end.record()
                        torch.cuda.synchronize()
                        self.lat_fwd_ms_sum += float(self._evt_start.elapsed_time(self._evt_end))
        return score

    def process_image(self, img, crop_size=None):
        p_img = img
        if img.shape[2] < 3:
            im_b = p_img
            im_g = p_img
            im_r = p_img
            p_img = np.concatenate((im_b, im_g, im_r), axis=2)

        p_img = normalize(p_img, self.norm_mean, self.norm_std)
        if crop_size is not None:
            p_img, margin = pad_image_to_shape(p_img, crop_size, cv2.BORDER_CONSTANT, value=0)
            p_img = p_img.transpose(2, 0, 1)
            return p_img, margin

        p_img = p_img.transpose(2, 0, 1)
        return p_img

    # ---------- RGB-X ----------

    def sliding_eval_rgbX(self, img, modal_x, crop_size, stride_rate, device=None):
        crop_size = to_2tuple(crop_size)
        ori_rows, ori_cols, _ = img.shape
        processed_pred = np.zeros((ori_rows, ori_cols, self.class_num))

        for s in self.multi_scales:
            img_scale = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            if len(modal_x.shape) == 2:
                modal_x_scale = cv2.resize(modal_x, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
            else:
                modal_x_scale = cv2.resize(modal_x, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

            processed_pred += self.scale_process_rgbX(
                img_scale,
                modal_x_scale,
                (ori_rows, ori_cols),
                crop_size,
                stride_rate,
                device,
            )

        pred = processed_pred.argmax(2)
        return pred

    def scale_process_rgbX(self, img, modal_x, ori_shape, crop_size, stride_rate, device=None):
        new_rows, new_cols, _ = img.shape
        if new_cols <= crop_size[1] or new_rows <= crop_size[0]:
            input_data, input_modal_x, margin = self.process_image_rgbX(img, modal_x, crop_size)
            score = self.val_func_process_rgbX(input_data, input_modal_x, device)
            score = score[:, margin[0] : (score.shape[1] - margin[1]), margin[2] : (score.shape[2] - margin[3])]
        else:
            stride = (int(np.ceil(crop_size[0] * stride_rate)), int(np.ceil(crop_size[1] * stride_rate)))
            img_pad, margin = pad_image_to_shape(img, crop_size, cv2.BORDER_CONSTANT, value=0)
            modal_x_pad, margin = pad_image_to_shape(modal_x, crop_size, cv2.BORDER_CONSTANT, value=0)

            pad_rows = img_pad.shape[0]
            pad_cols = img_pad.shape[1]
            r_grid = int(np.ceil((pad_rows - crop_size[0]) / stride[0])) + 1
            c_grid = int(np.ceil((pad_cols - crop_size[1]) / stride[1])) + 1
            data_scale = torch.zeros(self.class_num, pad_rows, pad_cols).cuda(device)

            for grid_yidx in range(r_grid):
                for grid_xidx in range(c_grid):
                    s_x = grid_xidx * stride[0]
                    s_y = grid_yidx * stride[1]
                    e_x = min(s_x + crop_size[0], pad_cols)
                    e_y = min(s_y + crop_size[1], pad_rows)
                    s_x = e_x - crop_size[0]
                    s_y = e_y - crop_size[1]
                    img_sub = img_pad[s_y:e_y, s_x:e_x, :]
                    if len(modal_x_pad.shape) == 2:
                        modal_x_sub = modal_x_pad[s_y:e_y, s_x:e_x]
                    else:
                        modal_x_sub = modal_x_pad[s_y:e_y, s_x:e_x, :]

                    input_data, input_modal_x, tmargin = self.process_image_rgbX(img_sub, modal_x_sub, crop_size)
                    temp_score = self.val_func_process_rgbX(input_data, input_modal_x, device)
                    temp_score = temp_score[
                        :,
                        tmargin[0] : (temp_score.shape[1] - tmargin[1]),
                        tmargin[2] : (temp_score.shape[2] - tmargin[3]),
                    ]
                    data_scale[:, s_y:e_y, s_x:e_x] += temp_score

            score = data_scale
            score = score[:, margin[0] : (score.shape[1] - margin[1]), margin[2] : (score.shape[2] - margin[3])]

        score = score.permute(1, 2, 0)
        data_output = cv2.resize(score.cpu().numpy(), (ori_shape[1], ori_shape[0]), interpolation=cv2.INTER_LINEAR)
        return data_output

    def val_func_process_rgbX(self, input_data, input_modal_x, device=None):
        input_data = np.ascontiguousarray(input_data[None, :, :, :], dtype=np.float32)
        input_data = torch.FloatTensor(input_data).cuda(device)

        input_modal_x = np.ascontiguousarray(input_modal_x[None, :, :, :], dtype=np.float32)
        input_modal_x = torch.FloatTensor(input_modal_x).cuda(device)

        with torch.cuda.device(input_data.get_device()):
            with torch.no_grad():
                if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                    self._evt_start = torch.cuda.Event(enable_timing=True)
                    self._evt_end = torch.cuda.Event(enable_timing=True)
                    self._evt_start.record()

                if self._use_amp:
                    with torch.autocast(device_type="cuda", dtype=self._amp_dtype):
                        score = self.val_func(input_data, input_modal_x)
                else:
                    score = self.val_func(input_data, input_modal_x)

                self._fwd_calls_this_img += 1
                score = score[0]

                if self.is_flip:
                    input_data_flip = input_data.flip(-1)
                    input_modal_x_flip = input_modal_x.flip(-1)
                    if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                        self._evt_end.record()
                        torch.cuda.synchronize()
                        self.lat_fwd_ms_sum += float(self._evt_start.elapsed_time(self._evt_end))
                        self._evt_start.record()

                    if self._use_amp:
                        with torch.autocast(device_type="cuda", dtype=self._amp_dtype):
                            score_flip = self.val_func(input_data_flip, input_modal_x_flip)
                    else:
                        score_flip = self.val_func(input_data_flip, input_modal_x_flip)

                    self._fwd_calls_this_img += 1
                    score_flip = score_flip[0]

                    if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                        self._evt_end.record()
                        torch.cuda.synchronize()
                        self.lat_fwd_ms_sum += float(self._evt_start.elapsed_time(self._evt_end))

                    score += score_flip.flip(-1)
                else:
                    if self._count_forward_enabled and torch.cuda.is_available() and self._use_cuda_event:
                        self._evt_end.record()
                        torch.cuda.synchronize()
                        self.lat_fwd_ms_sum += float(self._evt_start.elapsed_time(self._evt_end))

                # Keep historical semantics: apply exp in the RGB-X branch; do not apply exp in RGB-only.
                score = torch.exp(score)

        return score

    def process_image_rgbX(self, img, modal_x, crop_size=None):
        """
        Expand single-channel X to 3 channels during preprocessing if the model requires it
        (based on the one-time channel probe).
        """
        p_img = img
        p_modal_x = modal_x

        if img.shape[2] < 3:
            im_b = p_img
            im_g = p_img
            im_r = p_img
            p_img = np.concatenate((im_b, im_g, im_r), axis=2)
        p_img = normalize(p_img, self.norm_mean, self.norm_std)

        if len(modal_x.shape) == 2:
            p_modal_x = normalize(p_modal_x, 0, 1)
        else:
            p_modal_x = normalize(p_modal_x, self.norm_mean, self.norm_std)

        if crop_size is not None:
            p_img, margin = pad_image_to_shape(p_img, crop_size, cv2.BORDER_CONSTANT, value=0)
            p_modal_x, _ = pad_image_to_shape(p_modal_x, crop_size, cv2.BORDER_CONSTANT, value=0)

            p_img = p_img.transpose(2, 0, 1)

            if len(modal_x.shape) == 2:
                p_modal_x = p_modal_x[np.newaxis, ...]
            else:
                p_modal_x = p_modal_x.transpose(2, 0, 1)

            if getattr(self, "_x_inferred_3ch", False) and p_modal_x.shape[0] == 1:
                p_modal_x = np.repeat(p_modal_x, 3, axis=0)

            return p_img, p_modal_x, margin

        p_img = p_img.transpose(2, 0, 1)
        if len(modal_x.shape) == 2:
            p_modal_x = p_modal_x[np.newaxis, ...]
        else:
            p_modal_x = p_modal_x.transpose(2, 0, 1)

        if getattr(self, "_x_inferred_3ch", False) and p_modal_x.shape[0] == 1:
            p_modal_x = np.repeat(p_modal_x, 3, axis=0)

        return p_img, p_modal_x
