import tiktoken
import torch 
from torch.utils.data import Dataset, DataLoader

max_length = 4
stride = 1
output_dim = 256
torch.manual_seed(1123)



# read the raw text from our copus
def read_raw_text(filepath):

    with open(filepath, 'r', encoding='utf-8') as f:
        raw_text = f.read()


    return raw_text



# init the dataset and dataloader

class GPTDataset(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)

        for i in range(0, len(token_ids)-max_length, stride):
            input_chunk = token_ids[i:i+max_length]
            target_chunk = token_ids[i+1:i+1+max_length]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)
    
    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]
    
def create_dataloader(txt, batch_size=4,max_length=256, stride=128, shuffle=False, drop_last=True, num_workers=0):

    tokenizer = tiktoken.get_encoding("gpt2")
    vocab_size = tokenizer.n_vocab
    dataset = GPTDataset(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                            num_workers=0)
    return dataloader, vocab_size




def build_input_embdeddings(inputs, batch_size, max_length, stride, output_dim):

    dataloader, vocab_size = create_dataloader(inputs, batch_size, max_length, stride,shuffle=True)

    embedding_layer = torch.nn.Embedding(vocab_size, output_dim)
    pos_embedding_layer = torch.nn.Embedding(max_length, output_dim)


    data_iter = iter(dataloader)
    inputs, targets = next(data_iter)

    embeddings = embedding_layer(inputs)
    pos_embeddings = pos_embedding_layer(torch.arange(max_length))
    input_embeddings = embeddings + pos_embeddings

    return input_embeddings



if __name__ == "__main__":

    print("Please select a corpus for data preprocessing:")

    # filepath = input()
    filepath = "the_verdict.txt"

    raw_text = read_raw_text(filepath=filepath)

    input_embeddings = build_input_embdeddings(raw_text, batch_size=8, max_length=512, stride=32, output_dim=256)

    print(input_embeddings.shape)
    print("\nData preprocessing finished! You got input_embeddings!")

