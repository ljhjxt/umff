import os
import torch
from models import Autoformer, Transformer, TimesNet, Nonstationary_Transformer, DLinear, FEDformer, \
    Informer, LightTS, Reformer, ETSformer, Pyraformer, PatchTST, MICN, Crossformer, FiLM, iTransformer_Uncertainty, \
    Koopa, iTransformer, PatchTST_Uncertainty, DLinear_Uncertainty, iInformer, \
    iReformer, UMFF_iFlowformer, iFlowformer, TimeMixer
from umff.models import UMFF_iReformer, UMFF_informer, UMFF_itrans, UMFF_patchtst


class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'TimesNet': TimesNet,
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Nonstationary_Transformer': Nonstationary_Transformer,
            'DLinear': DLinear,
            'DLinear_Uncertainty': DLinear_Uncertainty,
            'FEDformer': FEDformer,
            'Informer': Informer,
            'LightTS': LightTS,
            'Reformer': Reformer,
            'ETSformer': ETSformer,
            'PatchTST': PatchTST,
            'PatchTST_Uncertainty': PatchTST_Uncertainty,
            'Pyraformer': Pyraformer,
            'MICN': MICN,
            'Crossformer': Crossformer,
            'FiLM': FiLM,
            'iTransformer_Uncertainty': iTransformer_Uncertainty,
            'iTransformer': iTransformer,
            'Koopa': Koopa,
            'MyModel_patchtst': UMFF_patchtst,
            'MyModel_itrans': UMFF_itrans,
            'MyModel_informer': UMFF_informer,
            'iInformer': iInformer,
            'MyModel_iReformer': UMFF_iReformer,
            'iReformer': iReformer,
            'UMFF_iFlowformer': UMFF_iFlowformer,
            'iFlowformer': iFlowformer,
            'TimeMixer': TimeMixer,
            'Layer_PatchTST': Layer_PatchTST,   
            'MyModel_linear': MyModel_linear,   

        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu:
            # os.environ["CUDA_VISIBLE_DEVICES"] = str(
            #     self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass
