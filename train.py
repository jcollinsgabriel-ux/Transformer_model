from json import decoder
from os import mkdir
from pathlib import Path
from pyexpat import model
import warnings
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import WordLevelTrainer
from tokenizers.models import WordLevel
from tokenizers import Tokenizer
from datasets import load_dataset
from tqdm import tqdm
from config import get_config, get_weights_file_path
from torch.utils.tensorboard import SummaryWriter
from models import build_transformer
from dataset import BilingualDataset, causal_mask
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn
import torch


def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx = tokenizer_tgt.token_to_id('[SOS]')
    eos_idx = tokenizer_tgt.token_to_id('[EOS]')

   # precompute encoder output
    encoder_output = model.encode(source, source_mask)

    # iniialize the decoder input with the start of sentence token
    decoder_input = torch.empty(1, 1).fill_(sos_idx).to(device)

    while True:
        if decoder_input.size(1) == max_len:
            break

        # build mask for the target
        decoder_mask = causal_mask(decoder_input.size(
            1).type_as(source_mask).to(device))

        # calculate the output ofthe decoder
        out = model.decode(encoder_output, source_mask,
                           decoder_input, decoder_mask)

        # get the next token
        prob = model.project(out[:, -1])

        # get next word with maximum probability (because it is a greedy search)
        _, next_word = torch.max(prob, dim=1)

        # append to the decoder input
        decoder_input = torch.cat([decoder_input, torch.empty(
            1, 1).fill_(next_word.item()).to(device)], dim=1)

        if next_word == eos_idx:
            break

        return decoder_input.squeeze(0)


def run_valdiation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, global_state, writer, num_examples=2):
    model.eval()

    count = 0

    source_text = []
    expected = []
    predicted = []

    console_width = 80

    with torch.no_grad():
        for batch in validation_ds:

            count += 1

            encoder_input = batch['encoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)

            assert encoder_input.size(
                0) == 1, "Batch size should be 1 for validation"

            model_out = greedy_decode(
                model, encoder_input, encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)

            source_text = batch['src_tex'][0]
            target_text = batch['tgt_text'][0]

            model_out_text = tokenizer_tgt.decode(
                model_out.detach().cpu().numpy())

            source_text.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            print('_'*console_width)

            print(f"Source: {source_text}")
            print(f"Target: {target_text}")
            print(f"Predicted: {model_out_text}")

            if count == num_examples:
                break


def get_all_sentences(ds, lang):
    for item in ds:
        yield item['translation'][lang]


def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not tokenizer_path.exists():
        tokenizer = Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(
            special_tokens=['[UNK]', '[PAD]', '[SOS]', '[EOS]'], min_frequency=2)

    # train the tokenizer
        tokenizer.train_from_iterator(
            get_all_sentences(ds, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))

    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer


def get_ds(config):
    # load_ds
    ds_raw = load_dataset(
        'Helsinki-NLP/opus_books', f'{config['src_lang']}-{config['tgt_lang']}', split='train')

    # build tokenizer
    tokenizer_src = get_or_build_tokenizer(config, ds_raw, config['src_lang'])
    tokenizer_tgt = get_or_build_tokenizer(config, ds_raw, config['tgt_lang'])

    # split ds into training and validation ds
    train_ds_size = int(0.9 * len(ds_raw))
    val_ds_size = len(ds_raw) - train_ds_size

    train_ds_raw, val_ds_raw = random_split(
        ds_raw, [train_ds_size, val_ds_size])

    train_ds = BilingualDataset(train_ds_raw, tokenizer_src, tokenizer_tgt,
                                config['src_lang'], config['tgt_lang'], config['seq_len'])
    val_ds = BilingualDataset(val_ds_raw, tokenizer_src, tokenizer_tgt,
                              config['src_lang'], config['tgt_lang'], config['seq_len'])

    max_src_len = 0
    max_tgt_len = 0

    for item in ds_raw:
        src_ids = tokenizer_src.encode(
            item['translation'][config['src_lang']]).ids
        tgt_ids = tokenizer_tgt.encode(
            item['translation'][config['tgt_lang']]).ids
        max_src_len = max(max_src_len, len(src_ids))
        max_tgt_len = max(max_tgt_len, len(tgt_ids))

        print(f" The maximum length of the source sentence is {max_src_len}")
        print(f" The maximum length of the target sentence is {max_tgt_len}")

        # define the dataloader
        train_dataloader = DataLoader(
            train_ds, batch_size=config['batch_size'], shuffle=True)
        val_dataloader = DataLoader(
            val_ds, batch_size=config['batch_size'], shuffle=True)

    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt


def get_model(config, src_vocab_size, tgt_vocab_size):
    model = build_transformer(src_vocab_size, tgt_vocab_size,
                              config['seq_len'], config['seq_len'], config['d_model'])
    return model


def train_model(config):
    device = torch.device(
        'cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Using device: {device}")

    model_folder = Path(config['model_folder'])
    model_folder.mkdir(parents=True, exist_ok=True)
    print(f"Model folder created at {config['model_folder']}")

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt = get_ds(
        config)

    model = get_model(config, tokenizer_src.get_vocab_size(),
                      tokenizer_tgt.get_vocab_size())

    # tensorboard
    writer = SummaryWriter(config['experiment_name'])

    # optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config['lr'], eps=1e-9)

    initial_epoch = 0
    global_step = 0

    if config['preload']:
        model_filename = get_weights_file_path(config, config['preload'])
        print(f"preloading model weights from {model_filename}")

        state = torch.load(model_filename)
        model.load_state_dict(state['model_state_dict'])
        optimizer.load_state_dict(state['optimizer_state_dict'])
        initial_epoch = state['epoch'] - 1
        global_step = state['global_step']

        # loss function
    loss_fn = nn.CrossEntropyLoss(
        ignore_index=tokenizer_tgt.token_to_id('[PAD]'), label_smoothing=0.1)

    # training loop
    for epoch in range(initial_epoch, config['num_epoch']):

        batch_iterator = tqdm(
            train_dataloader, desc=f'processing epoch {epoch:02d}')

        for batch in batch_iterator:
            model.train()

            encoder_input = batch['encoder_input'].to(device)
            decoder_input = batch['decoder_input'].to(device)
            encoder_mask = batch['encoder_mask'].to(device)
            decoder_mask = batch['decoder_mask'].to(device)

            # run tensors through transformer
            encoder_output = model.encode(encoder_input, encoder_mask)
            decoder_output = model.decode(
                encoder_output, encoder_mask, decoder_input, decoder_mask)

            proj_output = model.project(decoder_output)

            # comparison between the proj output and the label
            label = batch['label'].to(device)

            loss = loss_fn(
                proj_output.view(-1, tokenizer_tgt.get_vocab_size()),
                label.view(-1)
            )

            batch_iterator.set_postfix({'loss': f'{loss.item():6.3f}'})

            writer.add_scalar('train_loss', loss.item(), global_step)
            writer.flush()

            # back propagation
            loss.backward()

            # update the weights
            optimizer.step()
            optimizer.zero_grad()

            run_validation = greedy_decode(
                model, tokenizer_src, tokenizer_tgt, config['seq_len'], device)
            global_step += 1

            # save the model
        model_filename = get_weights_file_path(config, f'{epoch:02d}')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step': global_step
        }, model_filename)


if __name__ == '__main__':

    warnings.filterwarnings('ignore')
    config = get_config()

    train_model(config)
