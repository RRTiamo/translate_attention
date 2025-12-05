import torch
from torch import nn
from torchinfo import summary

import config


class Attention(nn.Module):
    def forward(self, encoder_output, hidden):
        # decoder_output [batch_size, seq_len, d_hidden_size]
        # hidden [1,batch_size, d_hidden_size]
        # 注意力得分
        attention_score = torch.bmm(hidden.transpose(0, 1), encoder_output.transpose(1, 2))
        # attention_score [batch_size,1,seq_len]
        # 归一化
        attention_softmax = torch.softmax(attention_score, dim=-1)
        # attention_softmax [batch_size,1,seq_len]
        # decoder_output [batch_size,seq_len,d_hidden_size]
        # 加权求和
        context_vector = torch.bmm(attention_softmax, encoder_output)
        # context_vector [batch_size,1,d_hidden_size]
        return context_vector


class TranslationEncoder(nn.Module):
    # 编码层
    def __init__(self, vocab_size, padding_index):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=config.EMBEDDING_DIM,
                                      padding_idx=padding_index)
        self.gru = nn.GRU(input_size=config.EMBEDDING_DIM, hidden_size=config.ENCODER_HIDDEN_SIZE,
                          num_layers=config.ENCODER_LAYER, bidirectional=True, batch_first=True)

    def forward(self, X):
        embed = self.embedding(X)  # [batch_size,seq_len]
        out, hn = self.gru(embed)  # out [batch_size, seq_len, hidden_size] hn =[4, batch_size, hidden_size]
        last_layer_h1 = hn[-2]
        last_layer_hn = hn[-1]
        context_vector = torch.cat([last_layer_h1, last_layer_hn], dim=-1)  # [batch_size, 2*hidden_size]
        return out, context_vector  # [batch_size, 2*hidden_size] [128, 512]


# 解码层
class TranslationDecoder(nn.Module):
    def __init__(self, vocab_size, padding_index):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=config.EMBEDDING_DIM,
                                      padding_idx=padding_index)
        self.gru = nn.GRU(input_size=config.EMBEDDING_DIM,
                          hidden_size=config.DECODER_HIDDEN_SIZE,
                          batch_first=True)
        self.attention = Attention()
        self.linear = nn.Linear(in_features=2 * config.DECODER_HIDDEN_SIZE, out_features=vocab_size)

    # 这里的传播，只处理一个token，因为需要自回归生成
    def forward(self, x, hidden_0, encoder_output):
        # x [batch_size , 1]
        embed = self.embedding(x)  # [batch_size,1,embedding_dim]
        output, hn = self.gru(embed, hidden_0)  # [batch_size,1,d_hidden_size]
        # 计算注意力得到上下文向量
        # 将编码层的每一步隐藏状态和解码层的隐藏状态做点积
        context_vector = self.attention(encoder_output, hn)
        # context_vector [batch_size,1,d_hidden_size]
        # output [batch_size,1,d_hidden_size]
        # 拼接上下文和隐藏状态
        combined = torch.cat((context_vector, output), dim=-1)
        # context_vector [batch_size,1,d_hidden_size]
        # output [batch_size,1,d_hidden_size]
        # combined [batch_size,1,2*d_hidden_size]
        res = self.linear(combined)  # res = (batch_size,1,vocab_size)
        return res, hn  # hn确保下一个时间步接收到参数


if __name__ == '__main__':
    # 打印模型摘要
    encoder = TranslationEncoder(vocab_size=20000, padding_index=0).to('cuda')
    dummy_input = torch.randint(
        low=0,
        high=20000,
        size=(config.BATCH_SIZE, config.SEQ_LEN),
        dtype=torch.long,
        device='cuda'
    )
    decoder = TranslationDecoder(vocab_size=20000, padding_index=0).to('cuda')
    # summary(model, input_data=dummy_input)
    encoder_out, h0 = encoder(dummy_input)
    h0.unsqueeze_(0)
    decoder_input = torch.randint(
        low=0,
        high=20000,
        size=(config.BATCH_SIZE, 1),
        dtype=torch.long,
        device='cuda'
    )
    out, _ = decoder(decoder_input, h0, encoder_out)
    # print(out.shape)
    summary(encoder, input_data=dummy_input)
    #
    summary(decoder, input_data=(decoder_input, h0, encoder_out))

# ==========================================================================================
# TranslationEncoder                       [128, 512]                --
# ├─Embedding: 1-1                         [128, 32, 128]            2,560,000
# ├─GRU: 1-2                               [128, 32, 512]            1,775,616
# ==========================================================================================

# ==========================================================================================
# TranslationDecoder                       [128, 1, 20000]           --
# ├─Embedding: 1-1                         [128, 1, 128]             2,560,000
# ├─GRU: 1-2                               [128, 1, 512]             986,112
# ├─Linear: 1-3                            [128, 1, 20000]           10,260,000
# ==========================================================================================
