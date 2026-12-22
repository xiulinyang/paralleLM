import torch
import json
import argparse
import time
import random
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, PreTrainedTokenizerFast

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
import csv
from pathlib import Path

def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def append_csv(file_path, row):
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())

        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


NLI_LABELS = {"entailment": 0, "neutral": 1, "contradiction": 2}

class NLIDataset(Dataset):
    def __init__(self, language, split, tokenizer, max_length):
        path = f'xnli_data/{language}/{split}.jsonl'
        with open(path, encoding='utf-8') as f:
            data = [json.loads(x) for x in f]

        sep = [tokenizer.eos_token_id]
        pad = tokenizer.pad_token_id
        assert pad not in sep, "separator must differ from pad token"

        self.input_ids, self.masks, self.labels = [], [], []
        n_too_long = 0
        for x in data:
            ids = tokenizer.encode(x["sentence1"]) + sep + tokenizer.encode(x["sentence2"])
            if len(ids) > max_length:
                n_too_long += 1
                ids = ids[:max_length]
            mask = [1] * len(ids) + [0] * (max_length - len(ids))
            ids = ids + [pad] * (max_length - len(ids))
            self.input_ids.append(ids)
            self.masks.append(mask)
            self.labels.append(NLI_LABELS[x["label"]])

        print(f"{path}: {len(data)} pairs, {n_too_long} truncated")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (torch.tensor(self.input_ids[idx], dtype=torch.long),
                torch.tensor(self.masks[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.long))


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()

    total_loss = 0
    total_correct = 0
    total_samples = 0

    for input_batch, mask_batch, target_batch in val_loader:
        input_batch = input_batch.to(device)
        mask_batch = mask_batch.to(device)
        target_batch = target_batch.to(device)

        outputs = model(
            input_ids=input_batch,
            attention_mask=mask_batch,
            labels=target_batch
        )

        loss = outputs.loss
        logits = outputs.logits

        batch_size = target_batch.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (
                logits.argmax(dim=-1) == target_batch
        ).sum().item()

        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


def train(
        max_epochs,
        model,
        tokenizer_name,
        language,
        device,
        train_loader,
        val_loader,
        optimizer,
        lr,
        batch_size,
        strategy,
        seed,
        ckpt,
        patience=3,
        min_delta=0.0
):
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None
    print('Epoch\tTraining_Loss\tVal_Loss\tVal_acc\ttraining_time')
    print('=========================================================')
    for epoch in range(max_epochs):
        start_time = time.perf_counter()
        model.train()

        total_train_loss = 0
        total_samples = 0

        for input_batch, mask_batch, target_batch in train_loader:
            input_batch = input_batch.to(device)
            mask_batch = mask_batch.to(device)
            target_batch = target_batch.to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_batch,
                attention_mask=mask_batch,
                labels=target_batch
            )

            loss = outputs.loss

            loss.backward()
            optimizer.step()

            data_batch_size = target_batch.size(0)
            total_train_loss += loss.item() * data_batch_size
            total_samples += data_batch_size
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        train_time = time.perf_counter() - start_time
        train_loss = total_train_loss / total_samples

        # Validation
        val_loss, val_accuracy = evaluate(
            model, val_loader, device
        )

        append_csv(
            f"logs/ckpt/training_log_{tokenizer_name}_{seed}.csv",
            {
                "language": language,
                'model_name': tokenizer_name,
                "learning_rate": lr,
                "batch_size": batch_size,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "train_time": train_time,
                "strategy": strategy,
                "ckpt": ckpt
            }
        )

        print(f'{epoch + 1}/{max_epochs} | {train_loss:.4f} | {val_loss:.4f} | {val_accuracy:.4f} | {train_time:.4f}', flush=True)

        # Early stopping
        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            patience_counter = 0

            # Save best model weights on CPU
            best_model_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

        else:
            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{patience}"
            )

            if patience_counter >= patience:
                print("Early stopping triggered!")
                break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # checkpoint_dir = (
    #         Path("checkpoints")
    #         / f"{tokenizer_name}_lr{lr:g}_bs{batch_size}"
    # )
    #
    # checkpoint_dir.mkdir(parents=True, exist_ok=True)
    #
    # model.save_pretrained(checkpoint_dir)
    # tokenizer.save_pretrained(checkpoint_dir)

    return model


def prepare_dataset(language, tokenizer, batch_size, num_workers=0):
    print('prepare for training data')
    train_dataset = NLIDataset(language, 'train', tokenizer, 128)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=False)
    print('prepare for dev data')
    dev_dataset = NLIDataset(language, 'dev', tokenizer, 128)
    dev_loader = DataLoader(dataset=dev_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, drop_last=False)
    print('prepare for test data')
    test_dataset = NLIDataset(language, 'test', tokenizer, 128)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, drop_last=False)

    return train_loader, dev_loader, test_loader


if __name__ == '__main__':
    # test
    # tokenizer =  PreTrainedTokenizerFast.from_pretrained(f'parallelm/gpt2_small_EN_bpe_8192_parallel10_42')
    # tokenizer.pad_token = "<pad>"
    # assert tokenizer.pad_token_id == 1
    # assert tokenizer.eos_token_id == 2
    # ds = NLIDataset('en', 'dev', tokenizer, 128)
    # print(tokenizer.decode(ds.input_ids[0]))
    # print(ds.masks[0])
    #
    parser = argparse.ArgumentParser()
    parser.add_argument('language')
    parser.add_argument('-e', '--epoch', type=int, default=30)
    parser.add_argument("-m", "--model_name", required=True)
    parser.add_argument("-b", "--batch_size", type=int, required=True)
    parser.add_argument("-l", "--learning_rate", type=float, required=True)
    parser.add_argument('-f', '--fine_tuning_strategy', choices=['full', 'partial', 'linear'], default='partial')
    parser.add_argument('-s', '--seed', type=int, default=42)
    parser.add_argument("--revisions", nargs="+", default=[f"checkpoint-{c}" for c in range(0, 11)],
                        help="pretraining checkpoints (Hub branch/tag names) to fine-tune, one after another")
    args = parser.parse_args()
    seed = args.seed

    set_seed(seed)

    num_workers = 0
    batch_size = int(args.batch_size)
    language = args.language
    lr = args.learning_rate
    fine_tune_strategy = args.fine_tuning_strategy
    model_name = args.model_name
    model_name_name = model_name.split('/')[-1]
    epochs = args.epoch
    print("before loading tokenizer", flush=True)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)
    print("after loading tokenizer", flush=True)
    tokenizer.pad_token = "<pad>"
    print(tokenizer.pad_token_id)
    # assert tokenizer.pad_token_id == 1
    # assert tokenizer.eos_token_id == 2
    print('prepare training data!')
    train_loader, val_loader, test_loader = prepare_dataset(language, tokenizer, batch_size)
    print("data prepared!", flush=True)
    for ckpt in args.revisions:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=ckpt, num_labels=3)

        model.config.pad_token_id = tokenizer.pad_token_id

        print("before model.to(device)", flush=True)
        model = model.to(device)
        print("after model.to(device)", flush=True)
        if fine_tune_strategy == 'full':
            for param in model.parameters():
                param.requires_grad = True
        #    for name, param in model.named_parameters():
        #        print(name, param.requires_grad)
        elif fine_tune_strategy == 'partial':
            for param in model.parameters():
                param.requires_grad = False
            num_unfrozen_layers = 3
            for block in model.transformer.h[-num_unfrozen_layers:]:
                for param in block.parameters():
                    param.requires_grad = True

            for param in model.transformer.ln_f.parameters():
                param.requires_grad = True

            for param in model.score.parameters():
                param.requires_grad = True
        elif fine_tune_strategy == 'linear':
            for param in model.parameters():
                param.requires_grad = False
            for param in model.score.parameters():
                param.requires_grad = True

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
            weight_decay=0.01
        )

        train(
            epochs,
            model,
            model_name_name,
            language,
            device,
            train_loader,
            val_loader,
            optimizer,
            lr,
            batch_size,
            fine_tune_strategy,
            seed,
            ckpt,
            patience=3,
            min_delta=0.0
        )

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            device,
        )
        test_results = {
            'model_name': model_name_name,
            'language': language,
            'batch_size': batch_size,
            'seed': seed,
            'lr': lr,
            'test_loss': test_loss,
            'test_acc': test_accuracy,
           'ckpt':ckpt}

        append_csv(f'logs/ckpt/test_results_{model_name_name}_{seed}.tsv', test_results)

        print(f"Test loss: {test_loss:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")

        del model, optimizer
        torch.cuda.empty_cache()
