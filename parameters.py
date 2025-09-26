# Parameters used in the feature extraction, neural network model, and training the SELDnet can be changed here.
#
# Ideally, do not change the values of the default parameters. Create separate cases with unique <task-id> as seen in
# the code below (if-else loop) and use them. This way you can easily reproduce a configuration on a later time.


def get_params(argv='1'):
    print("SET: {}".format(argv))
    # ########### default parameters ##############
    params = dict(
        quick_test=False,  # To do quick test. Trains/test on small subset of dataset, and # of epochs

        finetune_mode=False,  # Finetune on existing model, requires the pretrained model path set - pretrained_model_weights

        # INPUT PATH
        dataset_dir='./data_2024/',  # Base folder containing the foa/mic and metadata folders

        # OUTPUT PATHS
        feat_label_dir='./data_2024/seld_feat_label/',  # Directory to dump extracted features and labels

        model_dir='models',  # Dumps the trained models and training curves in this folder
        dcase_output_dir='results',  # recording-wise results are dumped in this path.

        # DATASET LOADING PARAMETERS
        mode='dev',  # 'dev' - development or 'eval' - evaluation dataset
        dataset='mic',  # 'foa' - ambisonic or 'mic' - microphone signals

        # FEATURE PARAMS
        fs=24000,
        hop_len_s=0.02,
        label_hop_len_s=0.1,
        max_audio_len_s=60,
        nb_mel_bins=64,

        use_salsalite=False,  # Used for MIC dataset only. If true use salsalite features, else use GCC features
        raw_chunks=False,
        saved_chunks=False,
        fmin_doa_salsalite=50,
        fmax_doa_salsalite=2000,
        fmax_spectra_salsalite=9000,

        # MODEL TYPE
        model = 'seldnet',
        modality='audio',  # 'audio' or 'audio_visual'
        multi_accdoa=False,  # False - Single-ACCDOA or True - Multi-ACCDOA
        thresh_unify=15,    # Required for Multi-ACCDOA only. Threshold of unification for inference in degrees.

        # DNN MODEL PARAMETERS
        label_sequence_length=50,    # Feature sequence length
        batch_size=64,              # Batch size
        eval_batch_size=64,
        dropout_rate=0.05,           # Dropout rate, constant for all layers
        nb_cnn2d_filt=64,           # Number of CNN nodes, constant for each layer
        f_pool_size=[4, 4, 2],      # CNN frequency pooling, length of list = number of CNN layers, list value = pooling per layer

        nb_heads=8,
        nb_self_attn_layers=2,
        nb_transformer_layers=2,
        nb_rnn_layers=2,
        rnn_size=128,
        nb_fnn_layers=1,
        fnn_size=128,  # FNN contents, length of list = number of layers, list value = number of nodes

        nb_epochs=300,  # Train for maximum epochs
        eval_freq=25, # evaluate every x epochs
        lr=1e-3,
        final_lr=1e-5, # final learning rate in cosine scheduler
        weight_decay=0.05,
        predict_tdoa=False,
        warmup=5, #number of warmup epochs
        relative_dist = True, # scales MSE loss with 1/d
        no_dist = False, # removes distance from loss, can be used if we don't want to perform distance estimation

        # METRIC
        average='macro',                 # Supports 'micro': sample-wise average and 'macro': class-wise average,
        segment_based_metrics=False,     # If True, uses segment-based metrics, else uses frame-based metrics
        evaluate_distance=True,          # If True, computes distance errors and apply distance threshold to the detections
        lad_doa_thresh=20,               # DOA error threshold for computing the detection metrics
        lad_dist_thresh=float('inf'),    # Absolute distance error threshold for computing the detection metrics
        lad_reldist_thresh=float('1'),  # Relative distance error threshold for computing the detection metrics

        #CST-former params
        encoder = 'conv',           # ['conv', 'ResNet', 'SENet']
        LinearLayer = False,        # Linear Layer right after attention layers (usually not used/employed in baseline model)
        FreqAtten = False,          # Use of Divided Spectro-Temporal Attention (DST Attention)
        ChAtten_DCA = False,        # Use of Divided Channel-S-T Attention (CST Attention)
        ChAtten_ULE = False,        # Use of Divided C-S-T attention with Unfold (Unfolded CST attention)
        CMT_block = False,          # Use of LPU & IRFNN
        CMT_split = False,          # Apply LPU & IRFNN on S, T attention layers independently
        use_ngcc = False,
        use_mfcc = False,
        
    )

    params['feature_label_resolution'] = int(params['label_hop_len_s'] // params['hop_len_s'])
    params['feature_sequence_length'] = params['label_sequence_length'] * params['feature_label_resolution']
    params['t_pool_size'] = [params['feature_label_resolution'], 1, 1]  # CNN time pooling
    params['patience'] = int(params['nb_epochs'])  # Stop training if patience is reached
    params['model_dir'] = params['model_dir'] + '_' + params['modality']
    params['dcase_output_dir'] = params['dcase_output_dir'] + '_' + params['modality']

    # ########### User defined parameters ##############
    if argv == '1':
        print("USING DEFAULT PARAMETERS\n")

    elif argv == '2':
        print("FOA + ACCDOA\n")
        params['quick_test'] = False
        params['dataset'] = 'foa'
        params['multi_accdoa'] = False

    elif argv == '3':
        print("FOA + multi ACCDOA\n")
        params['quick_test'] = False
        params['dataset'] = 'foa'
        params['multi_accdoa'] = True

    elif argv == '4':
        print("MIC + GCC + ACCDOA\n")
        params['quick_test'] = False
        params['dataset'] = 'mic'
        params['use_salsalite'] = False
        params['multi_accdoa'] = False

    elif argv == '5':
        print("MIC + SALSA + ACCDOA\n")
        params['quick_test'] = False
        params['dataset'] = 'mic'
        params['use_salsalite'] = True
        params['multi_accdoa'] = False

    elif argv == '6':
        print("MIC + GCC + multi ACCDOA\n")
        params['quick_test'] = False
        params['dataset'] = 'mic'
        params['use_salsalite'] = False
        params['multi_accdoa'] = True
        params['n_mics'] = 4

    elif argv == '7':
        print("MIC + SALSA + multi ACCDOA\n")
        params['quick_test'] = False
        params['dataset'] = 'mic'
        params['use_salsalite'] = True
        params['multi_accdoa'] = True

    elif argv == '9': # TDOA pre-training
        print("RAW AUDIO CHUNKS w/ NGCC model + multi ACCDOA, TDOA-pretraining\n")
        params['label_sequence_length'] = 1 # use only one time frame for tdoa training
        params['feature_sequence_length'] = params['label_sequence_length'] * params['feature_label_resolution']
        params['raw_chunks'] = True
        params['pretrained_model_weights'] = 'blah.h5'
        params['quick_test'] = False
        params['dataset'] = 'mic'
        params['use_salsalite'] = False
        params['multi_accdoa'] = True
        params['n_mics'] = 4
        params['model'] = 'ngccmodel'
        params['ngcc_channels'] = 32
        params['ngcc_out_channels'] = 16 
        params['saved_chunks'] = True
        params['use_mel'] = False
        params['nb_epochs'] = 1
        params['predict_tdoa'] = True
        params['lambda'] = 1.0 # set to 1.0 to only train tdoa, and 0.0 to only train SELD
        params['max_tau'] = 6
        params['tracks'] = 3
        params['fixed_tdoa'] = False
        params['batch_size'] = 32
        params['lr'] = 1e-4
        params['warmup'] = 0

    elif argv == '10': # fine-tuning from tdoa-pretrained model
        print("RAW AUDIO CHUNKS w/ NGCC model + multi ACCDOA, pre-trained TDOA features\n")
        params['finetune_mode'] = True
        params['raw_chunks'] = True
        params['pretrained_model_weights'] = 'models/9_tdoa-3tracks-16channels.h5'
        params['quick_test'] = False
        params['dataset'] = 'mic'
        params['use_salsalite'] = False
        params['multi_accdoa'] = True
        params['n_mics'] = 4
        params['model'] = 'ngccmodel'
        params['ngcc_channels'] = 32
        params['ngcc_out_channels'] = 16
        params['saved_chunks'] = True
        params['use_mel'] = True

        params['predict_tdoa'] = False
        params['lambda'] = 0.0 # set to 1.0 to only train tdoa, and 0.0 to only train SELD
        params['max_tau'] = 6
        params['tracks'] = 3
        params['fixed_tdoa'] = True


    elif argv == '32':
        print("[CST-former: Divided Channel Attention] FOA + Multi-ACCDOA + CST_DCA + CMT (S dim : 16)\n")
        params['model'] = 'cstformer'
        params['quick_test'] = False
        params['multi_accdoa'] = True
        params['t_pooling_loc'] = 'front'

        params['FreqAtten'] = True
        params['ChAtten_DCA'] = True
        params['CMT_block'] = True

        params["f_pool_size"] = [2, 2, 1]
        params['t_pool_size'] = [params['feature_label_resolution'], 1, 1]
        params['fnn_size'] = 256

    elif argv == '33':
        print("[CST-former: Unfolded Local Embedding] GCC + Multi-ACCDOA + CST Unfold + CMT (S dim : 16)\n")
        params['model'] = 'cstformer'
        params['quick_test'] = False
        params['multi_accdoa'] = True
        params['t_pooling_loc'] = 'front'

        params['FreqAtten'] = True
        params['ChAtten_ULE'] = True
        params['CMT_block'] = True

        params["f_pool_size"] = [1,2,2] 
        params['t_pool_size'] = [1,1, params['feature_label_resolution']]
        params['nb_fnn_layers'] = 1
        params['fnn_size'] = 256
        params['nb_channels'] = 10

    elif argv == '34':
        print("[CST-former: Unfolded Local Embedding] SALSA-LITE + Multi-ACCDOA + CST Unfold + CMT (S dim : 16)\n")
        params['model'] = 'cstformer'
        params['use_salsalite'] = True
        params['quick_test'] = False
        params['multi_accdoa'] = True
        params['t_pooling_loc'] = 'front'

        params['FreqAtten'] = True
        params['ChAtten_ULE'] = True
        params['CMT_block'] = True

        params["f_pool_size"] = [1,4,6]
        params['t_pool_size'] = [1,1, params['feature_label_resolution']]
        params['nb_fnn_layers'] = 1
        params['fnn_size'] = 256

    elif argv == '333': #CST former with NGCC-PHAT
        print("[CST-former: Unfolded Local Embedding] FOA + Multi-ACCDOA + CST Unfold + CMT (S dim : 16)\n")
        params['model'] = 'cstformer'
        params['use_ngcc'] = True
        params['quick_test'] = False
        params['multi_accdoa'] = True
        params['t_pooling_loc'] = 'front'

        params['FreqAtten'] = True
        params['ChAtten_ULE'] = True
        params['CMT_block'] = True

        params["f_pool_size"] = [1,1,1] # change to [1, 1, 1] to use the "Large" version
        params['t_pool_size'] = [1,1, params['feature_label_resolution']]
        params['nb_fnn_layers'] = 1
        params['fnn_size'] = 256

        params['finetune_mode'] = True  # Need True to load pretrained weights
        params['raw_chunks'] = True
        params['pretrained_model_weights'] = 'models/333_cst-3t16c-large.h5'  # Using CST-Former Large model
        params['dataset'] = 'mic'
        params['n_mics'] = 4
        params['ngcc_channels'] = 32
        params['ngcc_out_channels'] = 16
        params['saved_chunks'] = True
        params['use_mel'] = True
        params['use_mfcc'] = False

        params['predict_tdoa'] = False
        params['lambda'] = 0.0 # set to 1.0 to only train tdoa, and 0.0 to only train SELD
        params['max_tau'] = 6
        params['tracks'] = 3
        params['fixed_tdoa'] = True

        # Optimize batch size for multi-GPU DataParallel
        params['batch_size'] = 64  # Further increased batch size to 64 for better GPU utilization
        params['eval_batch_size'] = 64

        # Debug settings - use smaller dataset for testing
        params['quick_test'] = False  # Disable quick test mode for full evaluation

        # Add evaluation mode settings - using 'dev' mode as README refers to development dataset
        params['mode'] = 'dev'  # Use dev mode since README mentions "test split of development dataset"
        params['cst_type'] = 'large'  # Explicitly specify Large model
        params['nb_epochs'] = 1  # Just evaluate pretrained model, don't train

    elif argv == '444': # Fine-tuning configuration for F-score improvement
        print("[FINE-TUNING] CST-Former Large Model Optimization for F-score 20%+\n")

        # Base CST-Former + NGCC configuration
        params['model'] = 'cstformer'
        params['use_ngcc'] = True
        params['multi_accdoa'] = True
        params['t_pooling_loc'] = 'front'

        params['FreqAtten'] = True
        params['ChAtten_ULE'] = True
        params['CMT_block'] = True

        params["f_pool_size"] = [1,1,1] # Large version
        params['t_pool_size'] = [1,1, params['feature_label_resolution']]
        params['nb_fnn_layers'] = 1
        params['fnn_size'] = 256

        # Load pretrained model for fine-tuning
        params['finetune_mode'] = True
        params['raw_chunks'] = True
        params['pretrained_model_weights'] = 'models/333_cst-3t16c-large.h5'
        params['dataset'] = 'mic'
        params['n_mics'] = 4
        params['ngcc_channels'] = 32
        params['ngcc_out_channels'] = 16
        params['saved_chunks'] = True
        params['use_mel'] = True
        params['use_mfcc'] = False

        params['predict_tdoa'] = False
        params['lambda'] = 0.0
        params['max_tau'] = 6
        params['tracks'] = 3
        params['fixed_tdoa'] = True

        # 🎯 FINE-TUNING OPTIMIZATIONS FOR F-SCORE IMPROVEMENT

        # Extended training for continued learning
        params['nb_epochs'] = 50  # Increased from 1 to 50
        params['eval_freq'] = 5   # Evaluate every 5 epochs

        # Optimized learning rate for fine-tuning
        params['lr'] = 1e-5       # Much lower for fine-tuning (was 1e-3)
        params['final_lr'] = 1e-7 # Even lower final rate
        params['weight_decay'] = 0.01  # Reduced weight decay (was 0.05)
        params['warmup'] = 2      # Shorter warmup (was 5)

        # Improved batch configuration
        params['batch_size'] = 32      # Smaller for better gradients (was 64)
        params['eval_batch_size'] = 64 # Keep larger for evaluation
        params['dropout_rate'] = 0.02  # Lower dropout for fine-tuning (was 0.05)

        # Tighter thresholds for better detection
        params['thresh_unify'] = 10         # Tighter unification (was 15)
        params['detection_threshold'] = 0.3  # Lower SED detection threshold for higher recall

        # Training control
        params['patience'] = 25        # Stop if no improvement for 25 epochs
        params['quick_test'] = False   # Full dataset

        # Use dev mode for training on development dataset
        params['mode'] = 'dev'
        params['cst_type'] = 'large'

        print("🎯 TARGET: Improve F-score from 13.7% to 20%+")
        print("🚀 Key improvements:")
        print("   - Extended training: 50 epochs")
        print("   - Lower learning rate: 1e-5")
        print("   - Smaller batch size: 32")
        print("   - Reduced dropout: 0.02")
        print("   - Early stopping: 25 patience")

    elif argv == '555': # Strategy 1: Aggressive Detection + Higher LR
        print("[AGGRESSIVE BOOST] Ultra-low threshold + Higher LR for F-score 20%+\n")

        # Base CST-Former + NGCC configuration
        params['model'] = 'cstformer'
        params['use_ngcc'] = True
        params['multi_accdoa'] = True
        params['t_pooling_loc'] = 'front'

        params['FreqAtten'] = True
        params['ChAtten_ULE'] = True
        params['CMT_block'] = True

        params["f_pool_size"] = [1,1,1] # Large version
        params['t_pool_size'] = [1,1, params['feature_label_resolution']]
        params['nb_fnn_layers'] = 1
        params['fnn_size'] = 256

        # Load pretrained model
        params['finetune_mode'] = True
        params['raw_chunks'] = True
        params['pretrained_model_weights'] = 'models_audio/444_finetune_run_dev_split0_multiaccdoa_mic_gcc_model.h5'  # Use improved model
        params['dataset'] = 'mic'
        params['n_mics'] = 4
        params['ngcc_channels'] = 32
        params['ngcc_out_channels'] = 16
        params['saved_chunks'] = True
        params['use_mel'] = True
        params['use_mfcc'] = False

        params['predict_tdoa'] = False
        params['lambda'] = 0.0
        params['max_tau'] = 6
        params['tracks'] = 3
        params['fixed_tdoa'] = True

        # 🚀 AGGRESSIVE OPTIMIZATIONS FOR F-SCORE BOOST

        # Ultra-low detection threshold for maximum recall
        params['detection_threshold'] = 0.15  # Much lower than 0.3

        # Higher learning rate for faster convergence
        params['lr'] = 5e-5           # Higher than previous 1e-5
        params['final_lr'] = 1e-6     # Still conservative final
        params['weight_decay'] = 0.005 # Lower weight decay
        params['warmup'] = 1          # Shorter warmup

        # More aggressive training
        params['nb_epochs'] = 30      # Shorter for fast iteration
        params['eval_freq'] = 3       # Evaluate every 3 epochs
        params['batch_size'] = 24     # Smaller batch for better gradients
        params['eval_batch_size'] = 64
        params['dropout_rate'] = 0.01 # Lower dropout

        # Tighter thresholds
        params['thresh_unify'] = 5    # Much tighter unification

        # Early stopping
        params['patience'] = 15       # Faster stopping
        params['quick_test'] = False
        params['mode'] = 'dev'
        params['cst_type'] = 'large'

        print("🚀 AGGRESSIVE STRATEGY ACTIVATED:")
        print("   - Detection threshold: 0.15 (ultra-low for max recall)")
        print("   - Learning rate: 5e-5 (3.3x higher)")
        print("   - Evaluation every 3 epochs")
        print("   - Tighter unification: 5 degrees")
        print("   - Target: F-score 20%+")

    elif argv == '666': # Strategy 2: Focal Loss + Class Balancing
        print("[FOCAL LOSS STRATEGY] Class Balancing + Focal Loss for F-score 20%+\n")

        # Base CST-Former + NGCC configuration
        params['model'] = 'cstformer'
        params['use_ngcc'] = True
        params['multi_accdoa'] = True
        params['t_pooling_loc'] = 'front'

        params['FreqAtten'] = True
        params['ChAtten_ULE'] = True
        params['CMT_block'] = True

        params["f_pool_size"] = [1,1,1] # Large version
        params['t_pool_size'] = [1,1, params['feature_label_resolution']]
        params['nb_fnn_layers'] = 1
        params['fnn_size'] = 256

        # Load pretrained model
        params['finetune_mode'] = True
        params['raw_chunks'] = True
        params['pretrained_model_weights'] = 'models_audio/444_finetune_run_dev_split0_multiaccdoa_mic_gcc_model.h5'  # Use improved model
        params['dataset'] = 'mic'
        params['n_mics'] = 4
        params['ngcc_channels'] = 32
        params['ngcc_out_channels'] = 16
        params['saved_chunks'] = True
        params['use_mel'] = True
        params['use_mfcc'] = False

        params['predict_tdoa'] = False
        params['lambda'] = 0.0
        params['max_tau'] = 6
        params['tracks'] = 3
        params['fixed_tdoa'] = True

        # 🎯 FOCAL LOSS STRATEGY FOR CLASS IMBALANCE

        # Moderate detection threshold (between conservative and aggressive)
        params['detection_threshold'] = 0.2  # Between 0.15 and 0.3

        # Conservative learning rate for focal loss training
        params['lr'] = 3e-5           # Between 1e-5 and 5e-5
        params['final_lr'] = 5e-7     # Very low final rate
        params['weight_decay'] = 0.01 # Balanced regularization
        params['warmup'] = 2          # Short warmup

        # Focal loss parameters for class imbalance
        params['use_focal_loss'] = True     # Enable focal loss
        params['focal_alpha'] = 0.25        # Focus on hard examples
        params['focal_gamma'] = 2.0         # Standard focal loss gamma
        params['use_class_weights'] = True  # Apply class balancing weights
        params['label_smoothing'] = 0.1     # Reduce overconfidence

        # Extended training parameters for focal loss
        params['nb_epochs'] = 250     # Much longer training for better focal loss convergence
        params['eval_freq'] = 5       # Evaluate every 5 epochs
        params['batch_size'] = 64     # Increased batch size for better GPU utilization
        params['eval_batch_size'] = 128
        params['dropout_rate'] = 0.02 # Slight regularization

        # Moderate thresholds
        params['thresh_unify'] = 8    # Moderate unification

        # Much longer patience for extended focal loss training
        params['patience'] = 100      # Allow sufficient time for 250 epochs of class balancing
        params['quick_test'] = False
        params['mode'] = 'dev'
        params['cst_type'] = 'large'

        print("🎯 FOCAL LOSS STRATEGY ACTIVATED:")
        print("   - Focal Loss: α=0.25, γ=2.0 (addresses class imbalance)")
        print("   - Class weights: Automatic balancing")
        print("   - Detection threshold: 0.2 (moderate)")
        print("   - Learning rate: 3e-5 (conservative for focal)")
        print("   - Label smoothing: 0.1")
        print("   - Extended training: 40 epochs")
        print("   - Target: F-score 20%+ via class balancing")

    elif argv == '999':
        print("QUICK TEST MODE\n")
        params['quick_test'] = True

    else:
        print('ERROR: unknown argument {}'.format(argv))
        exit()

    if params['dataset'] == 'mic':
        if params['use_ngcc']:
            if params['use_mel']:
                params['nb_channels'] = int(params['ngcc_out_channels'] * params['n_mics'] * (params['n_mics'] - 1) / 2 +  params['n_mics'])
            else:
                params['nb_channels'] = int(params['ngcc_out_channels'] * params['n_mics'] * ( 1 + (params['n_mics'] - 1) / 2))
        elif params['use_salsalite']:
            params['nb_channels'] = 7
    else:
        params['nb_channels'] = 7


    if '2020' in params['dataset_dir']:
        params['unique_classes'] = 14
    elif '2021' in params['dataset_dir']:
        params['unique_classes'] = 12
    elif '2022' in params['dataset_dir']:
        params['unique_classes'] = 13
    elif '2023' in params['dataset_dir']:
        params['unique_classes'] = 13
    elif '2024' in params['dataset_dir']:
        params['unique_classes'] = 13
    elif 'sim' in params['dataset_dir']:
        params['unique_classes'] = 13

    for key, value in params.items():
        print("\t{}: {}".format(key, value))
    return params
