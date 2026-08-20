from pathlib import Path


def get_config():
    return {
        'batch_size': 8,
        'num_epoch': 30,
        'lr': 10**-4,
        'seq_len': 350,
        'd_model': 512,
        'src_lang': 'en',
        'tgt_lang': 'fi',
        'model_folder': 'weights',
        'model_basename': 'tmodel_',
        'preload': None,
        'tokenizer_file': 'tokenizer_{}.json',
        'experiment_name': 'run/tmodel'
    }


def get_weights_file_path(config, epoch):
    model_folder = config['model_folder']
    model_basename = config['model_basename']
    model_filename = f"{model_basename}{epoch}.pt"
    return str(Path('.') / model_folder / model_filename)
