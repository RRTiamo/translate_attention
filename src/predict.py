import torch
import config
from tokenizer import ChineseTokenizer, EnglishTokenizer
from module import TranslationDecoder, TranslationEncoder


def predict_batch(user_input, zh_tokenizer, en_tokenizer, encoder, decoder, device):
    encoder.eval()
    decoder.eval()
    with torch.no_grad():
        # 编码层
        encoder_output, context_vector = encoder(user_input)
        # 解码层
        batch_size = user_input.shape[0]
        # 数据准备 第一个时间步
        decoder_input = torch.full((batch_size, 1), en_tokenizer.sos_token_id).to(device)
        decoder_hidden = context_vector.unsqueeze(0)
        # 输出数据
        predict_list = [[] for _ in range(batch_size)]
        is_end = [False] * batch_size
        for t in range(config.SEQ_LEN):
            decoder_out, decoder_hidden = decoder(decoder_input, decoder_hidden, encoder_output)
            # decoder_out [batch_size,1,vocab_size] 一批概率分布，贪心解码，取最大的
            predict_indexes = torch.argmax(decoder_out, dim=-1)
            # 处理中间生成的输出
            for i in range(batch_size):
                if is_end[i]:  # 当前批次句子已经处理完成
                    continue
                else:
                    if predict_indexes[i].item() == en_tokenizer.eos_token_id:
                        is_end[i] = True  # 当前句子处理完成
                    else:
                        # 将此次结果加入预测列表
                        predict_list[i].append(predict_indexes[i].item())
            # 自回归
            decoder_input = predict_indexes
            if all(is_end):
                break  # 全处理完直接退出
        return predict_list


def predict(user_input, zh_tokenizer, en_tokenizer, encoder, decoder, device):
    # 中文输入转换为id
    input_index = zh_tokenizer.encode(user_input, config.SEQ_LEN)
    user_input = torch.tensor([input_index]).to(device)  # [batch_size，seq_len]
    # 批量预测
    predict_list = predict_batch(user_input, zh_tokenizer, en_tokenizer, encoder, decoder, device)
    res = en_tokenizer.decode(predict_list[0])
    return res


def run_predict():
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

    print('请输入中文：【按q或quit退出】')
    while True:
        user_input = input('请输入>')
        if user_input in ['q', 'quit']:
            break
        if user_input.strip() == '':
            continue
        # 预测
        res = predict(user_input, zh_tokenizer, en_tokenizer, encoder, decoder, device)
        print('翻译为：', res)


if __name__ == '__main__':
    run_predict()
