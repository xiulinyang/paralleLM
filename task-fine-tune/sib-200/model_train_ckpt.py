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


class CustomDataset(Dataset):
    def __init__(self, language, split, tokenizer, max_length):
        self.language = language
        self.split = split
        self.data_path = f'data_sib200/{self.language}/{split}.jsonl'
        with open(self.data_path, 'r') as jl:
            data = [json.loads(x) for x in jl.readlines()]

            self.input_output = [{'text': x['text'], 'label': x['label_id']} for x in data]

        encoded = tokenizer(
            [x["text"] for x in self.input_output],
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_attention_mask=True,
        )

        self.encoded_texts = encoded["input_ids"]
        self.attention_masks = encoded["attention_mask"]

    def __len__(self):
        return len(self.encoded_texts)

    def __getitem__(self, idx):
        label = torch.tensor(int(self.input_output[idx]['label']), dtype=torch.long)
        text = torch.tensor(self.encoded_texts[idx], dtype=torch.long)
        attention_mask = torch.tensor(
            self.attention_masks[idx],
            dtype=torch.long
        )
        return text, attention_mask, label

    def _longest_encoded_length(self):
        max_length = max([len(x) for x in self.encoded_texts])
        return max_length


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
            f"logs/ckpt/training_log_{tokenizer_name}_{ckpt}_{seed}.csv",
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
                'ckpt': ckpt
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
    train_dataset = CustomDataset(language, 'train', tokenizer, 128)
    train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=False)
    print('prepare for dev data')
    dev_dataset = CustomDataset(language, 'validation', tokenizer, 128)
    dev_loader = DataLoader(dataset=dev_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, drop_last=False)
    print('prepare for test data')
    test_dataset = CustomDataset(language, 'test', tokenizer, 128)
    test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False, drop_last=False)

    return train_loader, dev_loader, test_loader


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('language')
    parser.add_argument('-e', '--epoch', type=int, default=30)
    parser.add_argument("-m", "--model_name", required=True)
    parser.add_argument("-b", "--batch_size", type=int, required=True)
    parser.add_argument("-l", "--learning_rate", type=float, required=True)
    parser.add_argument('-f', '--fine_tuning_strategy', choices=['full', 'partial', 'linear'], default='full')
    parser.add_argument('-s', '--seed', type=int, default=42)
    parser.add_argument("--revisions", nargs="+", default=[f"checkpoint-{c}" for c in range(0, 11)],
                        help="pretraining checkpoints (Hub branch/tag names) to fine-tune, one after another")

    args = parser.parse_args()
    seed = args.seed
    num_workers = 0
    batch_size = int(args.batch_size)
    language = args.language
    lr = args.learning_rate
    fine_tune_strategy = args.fine_tuning_strategy
    model_name = args.model_name
    model_name_name = model_name.split('/')[-1]
    epochs = args.epoch
    print('check number of classes!')
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    print("after loading tokenizer", flush=True)
    print('prepare training data!')
    train_loader, val_loader, test_loader = prepare_dataset(language, tokenizer, batch_size)
    print("data prepared!", flush=True)

    label_class = len(json.load(open(f'data_sib200/{language}/labels.json', 'r')))
    for ckpt in args.revisions:
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, revision=ckpt, num_labels=label_class)
        print("before loading tokenizer", flush=True)
        model.config.pad_token_id = tokenizer.pad_token_id

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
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
            'ckpt': ckpt}

        append_csv(f'logs/ckpt/test_results_{model_name_name}_{seed}.tsv', test_results)

        print(f"Test loss: {test_loss:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        del model, optimizer
        torch.cuda.empty_cache()