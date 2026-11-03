# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

import atexit
import functools
import logging
import sys
import uuid
from typing import Any, Dict, Optional, Union

from hydra.utils import instantiate

from iopath.common.file_io import g_pathmgr
from numpy import ndarray

from sam3.train.utils.train_utils import get_machine_local_and_dist_rank, makedir
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

Scalar = Union[Tensor, ndarray, int, float]


def _coerce_to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _to_python_scalar(data: Scalar) -> Union[int, float]:
    if isinstance(data, Tensor):
        if data.numel() == 1:
            return data.detach().cpu().item()
        return data.detach().float().mean().cpu().item()
    if isinstance(data, ndarray):
        if data.size == 1:
            return data.item()
        return float(data.mean())
    return data


def make_tensorboard_logger(log_dir: str, **writer_kwargs: Any):
    makedir(log_dir)
    summary_writer_method = SummaryWriter
    return TensorBoardLogger(
        path=log_dir, summary_writer_method=summary_writer_method, **writer_kwargs
    )


def make_wandb_logger(project: str, dir: str, **init_kwargs: Any):
    makedir(dir)
    return WandBLogger(project=project, dir=dir, **init_kwargs)


class TensorBoardWriterWrapper:
    """
    A wrapper around a SummaryWriter object.
    """

    def __init__(
        self,
        path: str,
        *args: Any,
        filename_suffix: str = None,
        summary_writer_method: Any = SummaryWriter,
        **kwargs: Any,
    ) -> None:
        """Create a new TensorBoard logger.
        On construction, the logger creates a new events file that logs
        will be written to.  If the environment variable `RANK` is defined,
        logger will only log if RANK = 0.

        NOTE: If using the logger with distributed training:
        - This logger can call collective operations
        - Logs will be written on rank 0 only
        - Logger must be constructed synchronously *after* initializing distributed process group.

        Args:
            path (str): path to write logs to
            *args, **kwargs: Extra arguments to pass to SummaryWriter
        """
        self._writer: Optional[SummaryWriter] = None
        _, self._rank = get_machine_local_and_dist_rank()
        self._path: str = path
        if self._rank == 0:
            logging.info(
                f"TensorBoard SummaryWriter instantiated. Files will be stored in: {path}"
            )
            self._writer = summary_writer_method(
                log_dir=path,
                *args,
                filename_suffix=filename_suffix or str(uuid.uuid4()),
                **kwargs,
            )
        else:
            logging.debug(
                f"Not logging meters on this host because env RANK: {self._rank} != 0"
            )
        atexit.register(self.close)

    @property
    def writer(self) -> Optional[SummaryWriter]:
        return self._writer

    @property
    def path(self) -> str:
        return self._path

    def flush(self) -> None:
        """Writes pending logs to disk."""

        if not self._writer:
            return

        self._writer.flush()

    def close(self) -> None:
        """Close writer, flushing pending logs to disk.
        Logs cannot be written after `close` is called.
        """

        if not self._writer:
            return

        self._writer.close()
        self._writer = None


class TensorBoardLogger(TensorBoardWriterWrapper):
    """
    A simple logger for TensorBoard.
    """

    def log_dict(self, payload: Dict[str, Scalar], step: int) -> None:
        """Add multiple scalar values to TensorBoard.

        Args:
            payload (dict): dictionary of tag name and scalar value
            step (int, Optional): step value to record
        """
        if not self._writer:
            return
        for k, v in payload.items():
            self.log(k, v, step)

    def log(self, name: str, data: Scalar, step: int) -> None:
        """Add scalar data to TensorBoard.

        Args:
            name (string): tag name used to group scalars
            data (float/int/Tensor): scalar data to log
            step (int, optional): step value to record
        """
        if not self._writer:
            return
        self._writer.add_scalar(name, data, global_step=step, new_style=True)

    def log_hparams(
        self, hparams: Dict[str, Scalar], meters: Dict[str, Scalar]
    ) -> None:
        """Add hyperparameter data to TensorBoard.

        Args:
            hparams (dict): dictionary of hyperparameter names and corresponding values
            meters (dict): dictionary of name of meter and corersponding values
        """
        if not self._writer:
            return
        self._writer.add_hparams(hparams, meters)


class WandBLogger:
    """
    A simple logger wrapper around Weights & Biases.
    """

    def __init__(
        self,
        project: str,
        dir: str,
        name: Optional[str] = None,
        entity: Optional[str] = None,
        group: Optional[str] = None,
        tags: Optional[Any] = None,
        mode: str = "online",
        config: Optional[Dict[str, Any]] = None,
        **init_kwargs: Any,
    ) -> None:
        self._wandb = None
        self._run = None
        self._wandb_step = 0
        _, self._rank = get_machine_local_and_dist_rank()
        if self._rank != 0:
            return

        try:
            import wandb
        except Exception as e:
            logging.warning(f"W&B import failed. wandb logging disabled. Error: {e}")
            return

        self._wandb = wandb
        makedir(dir)

        init_payload = dict(
            project=project,
            entity=entity,
            name=name,
            group=group,
            tags=tags,
            mode=mode,
            config=config,
            dir=dir,
        )
        init_payload.update(init_kwargs)

        try:
            self._run = self._wandb.init(**init_payload)
        except Exception as e:
            # Common failure is missing API key in non-interactive shell.
            if mode != "offline":
                logging.warning(
                    f"W&B online init failed ({e}). Falling back to offline mode."
                )
                init_payload["mode"] = "offline"
                try:
                    self._run = self._wandb.init(**init_payload)
                except Exception as e2:
                    logging.warning(
                        f"W&B offline init also failed. wandb logging disabled. Error: {e2}"
                    )
                    self._run = None
            else:
                logging.warning(f"W&B init failed. wandb logging disabled. Error: {e}")
                self._run = None

        if self._run is not None:
            # Use explicit global_step as x-axis while keeping wandb's internal step monotonic.
            try:
                self._wandb.define_metric("global_step")
                self._wandb.define_metric("*", step_metric="global_step")
            except Exception:
                pass
            logging.info(
                f"W&B run started: project={project}, name={self._run.name}, id={self._run.id}, mode={self._run.settings.mode}"
            )
            atexit.register(self.close)

    def _next_wandb_step(self) -> int:
        self._wandb_step += 1
        return self._wandb_step

    def log_dict(self, payload: Dict[str, Scalar], step: int) -> None:
        if self._run is None:
            return
        safe_payload = {k: _to_python_scalar(v) for k, v in payload.items()}
        safe_payload["global_step"] = int(step)
        self._wandb.log(safe_payload, step=self._next_wandb_step(), commit=True)

    def log(self, name: str, data: Scalar, step: int) -> None:
        if self._run is None:
            return
        self._wandb.log(
            {"global_step": int(step), name: _to_python_scalar(data)},
            step=self._next_wandb_step(),
            commit=True,
        )

    def log_hparams(
        self, hparams: Dict[str, Scalar], meters: Dict[str, Scalar]
    ) -> None:
        if self._run is None:
            return
        try:
            self._run.config.update(hparams, allow_val_change=True)
        except Exception:
            pass
        try:
            meter_payload = {f"hparam/{k}": _to_python_scalar(v) for k, v in hparams.items()}
            meter_payload.update(
                {f"metric/{k}": _to_python_scalar(v) for k, v in meters.items()}
            )
            if meter_payload:
                self._wandb.log(meter_payload)
        except Exception:
            pass

    def close(self) -> None:
        if self._run is None:
            return
        self._wandb.finish()
        self._run = None


class Logger:
    """
    A logger class that can interface with multiple loggers. It now supports tensorboard only for simplicity, but you can extend it with your own logger.
    """

    def __init__(self, logging_conf):
        # allow turning off TensorBoard/W&B with "should_log: false" in config
        tb_config = logging_conf.tensorboard_writer
        tb_should_log = False
        if tb_config:
            tb_should_log = _coerce_to_bool(tb_config.pop("should_log", True))
        self.tb_logger = instantiate(tb_config) if tb_should_log else None
        wb_config = logging_conf.wandb_writer
        wb_should_log = False
        if wb_config:
            wb_should_log = _coerce_to_bool(wb_config.pop("should_log", True))
        self.wb_logger = instantiate(wb_config) if wb_should_log else None

    def log_dict(self, payload: Dict[str, Scalar], step: int) -> None:
        if self.tb_logger:
            self.tb_logger.log_dict(payload, step)
        if self.wb_logger:
            self.wb_logger.log_dict(payload, step)

    def log(self, name: str, data: Scalar, step: int) -> None:
        if self.tb_logger:
            self.tb_logger.log(name, data, step)
        if self.wb_logger:
            self.wb_logger.log(name, data, step)

    def log_hparams(
        self, hparams: Dict[str, Scalar], meters: Dict[str, Scalar]
    ) -> None:
        if self.tb_logger:
            self.tb_logger.log_hparams(hparams, meters)
        if self.wb_logger:
            self.wb_logger.log_hparams(hparams, meters)


# cache the opened file object, so that different calls to `setup_logger`
# with the same file name can safely write to the same file.
@functools.lru_cache(maxsize=None)
def _cached_log_stream(filename):
    # we tune the buffering value so that the logs are updated
    # frequently.
    log_buffer_kb = 10 * 1024  # 10KB
    io = g_pathmgr.open(filename, mode="a", buffering=log_buffer_kb)
    atexit.register(io.close)
    return io


def setup_logging(
    name,
    output_dir=None,
    rank=0,
    log_level_primary="INFO",
    log_level_secondary="ERROR",
):
    """
    Setup various logging streams: stdout and file handlers.
    For file handlers, we only setup for the master gpu.
    """
    # get the filename if we want to log to the file as well
    log_filename = None
    if output_dir:
        makedir(output_dir)
        if rank == 0:
            log_filename = f"{output_dir}/log.txt"

    logger = logging.getLogger(name)
    logger.setLevel(log_level_primary)

    # create formatter
    FORMAT = "%(levelname)s %(asctime)s %(filename)s:%(lineno)4d: %(message)s"
    formatter = logging.Formatter(FORMAT)

    # Cleanup any existing handlers
    for h in logger.handlers:
        logger.removeHandler(h)
    logger.root.handlers = []

    # setup the console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    if rank == 0:
        console_handler.setLevel(log_level_primary)
    else:
        console_handler.setLevel(log_level_secondary)

    # we log to file as well if user wants
    if log_filename and rank == 0:
        file_handler = logging.StreamHandler(_cached_log_stream(log_filename))
        file_handler.setLevel(log_level_primary)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logging.root = logger


def shutdown_logging():
    """
    After training is done, we ensure to shut down all the logger streams.
    """
    logging.info("Shutting down loggers...")
    handlers = logging.root.handlers
    for handler in handlers:
        handler.close()
