from Tempformer.utils.tools import dotdict
import torch


def TempformerConfig(sequence=int(72 * 2), label=72, pred=72, lag_values=0, buoy='42039'):

    args = dotdict()
    args.model = 'tempformer'                             # model of experiment, options: [tempformer, tempformerstack]
    args.data = 'custom'                                  # data
    args.root_path = f'data/{buoy}/'                      # root path of data file
    args.data_path = 'data1.csv'                          # data file
    args.features = 'S'                                   # forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate
    args.target = 'WTMP'                                  # target feature in S or MS task
    args.freq = 'h'                                       # freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h
    args.checkpoints = './tempformer_checkpoints'         # location of model checkpoint

    #------------------------------------------------------------------------------------------------------------#
    args.d_model = 512                                    # dimension of model
    args.n_heads = 16                                     # num of heads
    args.e_layers = 6                                     # num of encoder layers
    args.d_layers = 2                                     # num of decoder layers
    args.d_ff = 1024                                      # dimension of fcn in model
    args.dropout = 0.0001                                 # dropout
    args.attn = 'prob'                                    # attention used in encoder, options:[prob, full]
    args.embed = 'timeF'                                  # time features encoding, options:[timeF, fixed, learned]
    args.activation = 'gelu'                              # activation
    #---------------------------------------------Dont Change Args---------------------------------------------------------------#
                                                          # Tempformer decoder input: concat[start token series(label_len), zero padding series(pred_len)]
    args.seq_len = sequence                               # input sequence length of Tempformer encoder
    args.label_len = label                                # start token length of Tempformer decoder
    args.pred_len = pred                                  # prediction sequence length

    args.enc_in = lag_values + 1                          # encoder input size
    args.dec_in = lag_values + 1                          # decoder input size
    args.c_out = 1                                        # output size
    args.factor = 10                                      # probsparse attn factor

    args.distil = True                                    # whether to use distilling in encoder
    args.output_attention = False                         # whether to output attention in encoder
    args.mix = True
    args.padding = 0
    args.s_layers = 3

    args.inverse = True
    args.do_predict = True
    args.batch_size = 32
    args.learning_rate = 0.0001
    args.loss = 'mae'
    args.lradj = 'type1'

    #------------------------------------------------- Dont Change Args -----------------------------------------------------------#
    args.use_amp = False                                  # whether to use automatic mixed precision training
    args.num_workers = 0
    args.itr = 1
    args.train_epochs = 10
    args.patience = 3
    args.des = 'exp'
    args.use_gpu = True if torch.cuda.is_available() else False
    args.gpu = 0
    args.use_multi_gpu = False
    args.devices = '0,1,2,3'
    args.detail_freq = args.freq
    args.freq = args.freq[-1:]

    return args


def TempformerV2Config(sequence=int(72 * 2), label=72, pred=72, lag_values=0, buoy='42039'):

    args = dotdict()
    args.model = 'tempformerv2'
    args.data = 'custom'
    args.root_path = f'data/{buoy}/'
    args.data_path = 'data1.csv'
    args.features = 'S'
    args.target = 'WTMP'
    args.freq = 'h'
    args.checkpoints = './tempformer_checkpoints'

    # Modernized Patch + Pre-LN Transformer defaults
    args.d_model = 128
    args.n_heads = 4
    args.e_layers = 3
    args.d_layers = 0
    args.d_ff = 256
    args.dropout = 0.15
    args.head_dropout = 0.25
    args.patch_len = 16
    args.stride = 8
    args.attn = 'sdpa'
    args.embed = 'timeF'
    args.activation = 'swiglu'

    args.seq_len = sequence
    args.label_len = label
    args.pred_len = pred

    args.enc_in = lag_values + 1
    args.dec_in = lag_values + 1
    args.c_out = 1
    args.factor = 10

    args.distil = False
    args.output_attention = False
    args.mix = False
    args.padding = 0
    args.s_layers = 3

    args.inverse = True
    args.do_predict = True
    args.batch_size = 32
    args.learning_rate = 0.0002
    args.optimizer = 'adamw'
    args.weight_decay = 0.01
    args.loss = 'huber_slope'
    args.lradj = 'cosine'

    args.use_amp = False
    args.num_workers = 0
    args.itr = 1
    args.train_epochs = 10
    args.patience = 4
    args.des = 'v2'
    args.use_gpu = True if torch.cuda.is_available() else False
    args.gpu = 0
    args.use_multi_gpu = False
    args.devices = '0,1,2,3'
    args.detail_freq = args.freq
    args.freq = args.freq[-1:]

    return args

