import time
from itertools import chain

import torch
from torch import optim, nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.dataset import get_dataloader
from tokenizer import ChineseTokenizer
import config
from module import TranslationDecoder, TranslationEncoder


def train_one_epoch(dataloader, encoder, decoder, optimizer, loss_fn, device):
    encoder.train()
    decoder.train()
    total_loss = 0
    for inputs, targets in tqdm(dataloader, desc='训练'):
        inputs = inputs.to(device)
        targets = targets.to(device)  # [batch_size,seq_len]
        # 编码器前向传播
        encoder_output,context_vector = encoder(inputs)  # [batch_size,2*hidden_size]
        # 解码器前向传播一个时间步
        # 数据准备
        decoder_input = targets[:, 0].unsqueeze(1)  # [batch_size,1]
        decoder_hidden = context_vector.unsqueeze(0)  # h0 = [1,batch_size,2*hidden_size]
        seq_len = inputs.shape[1]
        decoder_out_list = []
        for t in range(1, seq_len):
            # 预计输出 decoder_hidden传递
            decoder_out, decoder_hidden = decoder(decoder_input, decoder_hidden,encoder_output)
            # x,h0= [batch_size,2*hidden_size]
            decoder_out_list.append(decoder_out)  # 累计，最后算损失
            # 更新一轮的输入decoder_hidden已经自循环还剩input
            decoder_input = targets[:, t:t + 1]
        # 累计算损失
        # 预测值
        decoder_outs = torch.cat(decoder_out_list, dim=1)
        # decoder_outs = [batch_size,seq_len-1,vocab_size]
        decoder_outs = decoder_outs.reshape(-1, decoder_outs.shape[-1])
        # decoder_outs = [batch_size*seq_len-1,vocab_size]
        # 期望值
        target = targets[:, 1:]  # [batch_size,seq_len-1]
        target = target.reshape(-1)  # [batch_size*seq_len-1]
        # 计算损失
        loss = loss_fn(decoder_outs, target)
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def train():
    print('========== 训练开始 ==========')
    # =============================== 准备资源 ===============================
    # 设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # 分词器对象
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESS_DIR / 'zh_vocab.txt')
    en_tokenizer = ChineseTokenizer.from_vocab(config.PROCESS_DIR / 'en_vocab.txt')
    # 模型创建
    encoder = TranslationEncoder(zh_tokenizer.vocab_size, padding_index=zh_tokenizer.pad_token_id).to(device)
    decoder = TranslationDecoder(en_tokenizer.vocab_size, padding_index=en_tokenizer.pad_token_id).to(device)
    # 获取数据
    dataloader = get_dataloader()
    # 创建损失函数：忽略目标值的pad
    loss_fn = nn.CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)
    # 准备优化器 将两个参数合起来
    optimizer = optim.Adam(chain(encoder.parameters(), decoder.parameters()), lr=config.LEARNING_RATE)
    # 创建写入器
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime("%Y-%m-%d-%H-%M-%S"))
    # =============================== 准备结束 ===============================
    # =============================== 训练开始 ===============================
    best_loss = float('inf')
    for epoch in range(1, config.EPOCHS + 1):
        print(f"========== Epoch {epoch} ==========")
        avg_loss = train_one_epoch(dataloader, encoder, decoder, optimizer, loss_fn, device)
        writer.add_scalar('Loss', avg_loss, epoch)
        print(f'avg_loss：{avg_loss}')
        if best_loss > avg_loss:
            best_loss = avg_loss
            torch.save(encoder.state_dict(), config.MODELS_DIR / 'encoder.pt')
            torch.save(decoder.state_dict(), config.MODELS_DIR / 'decoder.pt')
            print('模型保存成功')
        else:
            print('模型未保存')
    # =============================== 训练结束 ===============================
    print('========== 训练结束 ==========')


if __name__ == '__main__':
    train()
