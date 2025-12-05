import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

import config
from tokenizer import ChineseTokenizer, EnglishTokenizer
from module import TranslationDecoder, TranslationEncoder
from dataset import get_dataloader
from predict import predict_batch


def evaluate(dataloader, encoder, decoder, zh_tokenizer, en_tokenizer, device):
    # references = [[ref1a, ref1b, ref1c], [ref2a]]
    references = []  # 参考译文，三维列表[ [ [],[] ],[] ]
    # predict_list = [hyp1, hyp2]
    pred = []  # 预测译文[ [] , [] ]
    special_token = [en_tokenizer.pad_token_id, en_tokenizer.sos_token_id, en_tokenizer.eos_token_id]
    for inputs, targets in tqdm(dataloader, desc='评估'):
        inputs = inputs.to(device)
        # 批量预测 predict_list = [ [], [],[] ]
        predict_list = predict_batch(inputs, zh_tokenizer, en_tokenizer, encoder, decoder, device)
        targets = targets.tolist()  # [[],[],[]]
        # 计算得分
        pred.extend(predict_list)
        ref = [[[index for index in target if index not in special_token]] for target in targets]
        references.extend(ref)
    return corpus_bleu(references, pred)


def run_evaluate():
    # 准备资源
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 准备分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESS_DIR / 'en_vocab.txt')
    # 准备模型
    encoder = TranslationEncoder(zh_tokenizer.vocab_size, zh_tokenizer.pad_token_id).to(device)
    encoder.load_state_dict(torch.load(config.MODELS_DIR / 'encoder.pt'))
    decoder = TranslationDecoder(en_tokenizer.vocab_size, en_tokenizer.pad_token_id).to(device)
    decoder.load_state_dict(torch.load(config.MODELS_DIR / 'decoder.pt'))
    # 准备测试集数据
    dataloader = get_dataloader(False)
    # 批量预测得到分数
    blue = evaluate(dataloader, encoder, decoder, zh_tokenizer, en_tokenizer, device)
    print(f"blue分数：{blue}")


if __name__ == '__main__':
    run_evaluate()
