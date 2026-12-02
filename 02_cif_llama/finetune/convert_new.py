"""
Convert the pickle file containing the pre-processed (by crystallm) CIF files to text file(s) for downstream tasks.

The text files contain cif_strings, each occupying a line in the text file.

A cif_string in the pickle file has the following format:

"# NOMAD Entry G7O1f1V0BZ1xvudZeD3zoDZUngoq GeRu4Sn GeRu4Sn F-43m\n# generated using pymatgen\ndata_Sn4Ge4Ru16\nrest_of_cif ...\n"

"""


import gzip
import pickle
import argparse
import random
import os
from tqdm import tqdm

def load_cifs(pickle_file):
    with gzip.open(pickle_file, 'rb') as f:
        data = pickle.load(f)
    return data

def split_data(data, train_ratio=0.9, valid_ratio=0.05, test_ratio=0.05, seed=42):
    random.seed(seed)
    random.shuffle(data)
    n_total = len(data)
    n_train = int(n_total * train_ratio)
    n_valid = int(n_total * valid_ratio)
    n_test = n_total - n_train - n_valid
    train_data = data[:n_train]
    valid_data = data[n_train:n_train+n_valid]
    test_data = data[n_train+n_valid:]
    return train_data, valid_data, test_data

def save_txt(data, filename):
    n_total = 0
    n_saved = 0
    with open(filename, 'w', encoding='utf-8') as fout:
        for item in tqdm(data, desc=f"Saving to {filename}"):
            _, item = item
            item = item.encode('unicode_escape').decode()

            n_total += 1
            # 处理每条CIF样本
            if isinstance(item, list):
                line = ' '.join(item)
            else:
                line = item

            if not line:
                continue
           
            # Remove prefix before data_ in the cif string
            idx = line.find('data_')
            if idx != -1:
                # Keep from 'data_' to the end of the line
                line = line[idx:]

            fout.write(line + '<|end_of_cif|>' + '\n')
            n_saved += 1

    print(f"Saved {n_saved}/{n_total} samples to {filename}")

def convert_and_split(pickle_file, output_dir, train_ratio, valid_ratio, test_ratio, seed=42):
    os.makedirs(output_dir, exist_ok=True)

    data = load_cifs(pickle_file)
    print(f"Loaded {len(data)} CIF samples from {pickle_file}")

    train_data, valid_data, test_data = split_data(data, train_ratio, valid_ratio, test_ratio, seed)

    save_txt(train_data, os.path.join(output_dir, "train.txt"))
    save_txt(valid_data, os.path.join(output_dir, "valid.txt"))
    save_txt(test_data, os.path.join(output_dir, "test.txt"))

    print("Done splitting and saving!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_pickle", type=str, required=True, help="Path to the input .pkl.gz file")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the txt files")
    parser.add_argument("--train_ratio", type=float, default=0.9, help="Train split ratio")
    parser.add_argument("--valid_ratio", type=float, default=0.05, help="Valid split ratio")
    parser.add_argument("--test_ratio", type=float, default=0.05, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    args = parser.parse_args()

    convert_and_split(
        pickle_file=args.input_pickle,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )


