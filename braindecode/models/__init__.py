"""Some predefined network architectures for EEG decoding."""

import ast
import importlib
from typing import TYPE_CHECKING

_LAZY: dict[str, str]  # public name -> submodule, read below from the imports

# A new model needs one import line here. It gives type checkers the class and,
# read back at runtime, the lazy name -> submodule map and ``__all__``; so these
# imports are used although no code names them.
# ruff: noqa: F401
if TYPE_CHECKING:
    from ._onnx import export_onnx
    from .atcnet import ATCNet
    from .atms import ATMS
    from .attentionbasenet import AttentionBaseNet
    from .attn_sleep import AttnSleep
    from .axon import AXON
    from .barista import BaRISTA
    from .base import EEGModuleMixin
    from .bbl import BBL
    from .bendr import BENDR
    from .biot import BIOT
    from .brainbert import BrainBERT
    from .brainmodule import BrainModule
    from .brainof import BrainOF
    from .brainomni import BrainOmni, BrainTokenizer
    from .brant import Brant
    from .caresleepnet import CareSleepNet
    from .cbramod import CBraMod
    from .codebrain import CodeBrain
    from .contrawr import ContraWR
    from .coresleep import CoReSleep
    from .corteg import CORTEG
    from .csbrain import CSBrain
    from .ctnet import CTNet
    from .dance import DANCE
    from .deep4 import Deep4Net
    from .deepsleepnet import DeepSleepNet
    from .deepsoz import DeepSOZ
    from .dgcnn import DGCNN
    from .diver1 import DIVER1
    from .duin import DuIN
    from .eeg_clip import EEGCLIP
    from .eegconformer import EEGConformer
    from .eegdino import EEGDINO
    from .eeginception_erp import EEGInceptionERP
    from .eeginception_mi import EEGInceptionMI
    from .eegitnet import EEGITNet
    from .eegminer import EEGMiner
    from .eegnet import EEGNet
    from .eegnex import EEGNeX
    from .eegpt import EEGPT
    from .eegsimpleconv import EEGSimpleConv
    from .eegsym import EEGSym
    from .eegtcnet import EEGTCNet
    from .eegx import EEGX
    from .emg2qwerty import EMG2QwertyNet
    from .epint import EpiNT
    from .fbcnet import FBCNet
    from .fblightconvnet import FBLightConvNet
    from .fbmsnet import FBMSNet
    from .fnirs4d import FNIRS4D
    from .fnirs_cnn1d import FNIRSCNN1D
    from .fnirs_t import FNIRST, FNIRSPreT
    from .fnirsnet import FNIRSNet
    from .gcnsnet import GCNsNet
    from .geonirs import GeoNIRS
    from .guetschel2026 import Guetschel2026
    from .hybrid import HybridNet
    from .ifnet import IFNet
    from .jung_mae import JungMAE
    from .labram import Labram
    from .lisa import LISA
    from .lseqsleepnet import LSeqSleepNet
    from .luna import LUNA
    from .mapa import MAPA
    from .medformer import MEDFormer
    from .meggpt import MEGGPT
    from .megxl import MEGXL
    from .meta_neuromotor import MetaNeuromotorHand
    from .mirepnet import MIRepNet
    from .mscformer import MSCFormer
    from .msvtnet import MSVTNet
    from .mtrenirs import MtReNIRS
    from .mvpformer import MVPFormer
    from .neuropose import NeuroPose
    from .neurorvq import NeuroRVQ
    from .neurorvq_tokenizer import NeuroRVQTokenizer
    from .nice import NICE
    from .patchedtransformer import PBT
    from .popt import PopulationTransformer
    from .pratibha2 import Pratibha2
    from .resbilstm import ResBiLSTM
    from .reve import REVE
    from .samba import SAMBA
    from .sccnet import SCCNet
    from .seizure_transformer import SeizureTransformer
    from .sensingdynamics import SensingDynamics
    from .seqsleepnet import SeqSleepNet
    from .shallow_fbcsp import ShallowFBCSPNet
    from .signal_jepa import (
        SignalJEPA,
        SignalJEPA_Contextual,
        SignalJEPA_PostLocal,
        SignalJEPA_PreLocal,
    )
    from .sinc_shallow import SincShallowNet
    from .sleep_stager_blanco_2020 import SleepStagerBlanco2020
    from .sleep_stager_chambon_2018 import SleepStagerChambon2018
    from .sleepfm import SleepFM, SleepFMStager
    from .sleeptransformer import SleepTransformer
    from .sparcnet import SPARCNet
    from .sstdpn import SSTDPN
    from .steegformer import STEEGFormer
    from .syncnet import SyncNet
    from .tccnet import TCCNet
    from .tcformer import TCFormer
    from .tcn import BDTCN, TCN
    from .tfm_tokenizer import TFMTokenizer, TFMTokenizerOutput
    from .tidnet import TIDNet
    from .tinymyo import TinyMyo
    from .tmsanet import TMSANet
    from .tsinception import TSception
    from .universal_brain import UniversalBrainModel
    from .usleep import USleep
    from .util import (
        _init_models_dict,
        build_model_config,
        extract_channel_locations_from_chs_info,
        models_mandatory_parameters,
        positions_from_chs_info,
    )
    from .vemg2pose import VEMG2Pose
    from .zuna import ZUNA
else:  # hidden from checkers so misspelled names stay errors

    def _type_checking_imports():
        # The loader reads this source from a directory or a zip archive.
        tree = ast.parse(__spec__.loader.get_source(__name__))
        block = next(node for node in tree.body if isinstance(node, ast.If))
        return {alias.name: imp.module for imp in block.body for alias in imp.names}

    # Each submodule is imported on first attribute access (PEP 562), so
    # ``import braindecode`` does not load every model.
    _LAZY = _type_checking_imports()
    __all__ = list(_LAZY)

    def __getattr__(name):
        if name in _LAZY:
            value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        elif name in _LAZY.values():
            value = importlib.import_module(f".{name}", __name__)
        else:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        globals()[name] = value
        return value

    def __dir__():
        return sorted(set(globals()) | set(__all__))
