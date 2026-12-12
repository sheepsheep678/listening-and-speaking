from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
import os
import glob
import re  # 新增正则表达式模块

model_dir = "iic/SenseVoiceSmall"

model = AutoModel(
    model=model_dir,
    trust_remote_code=False,
    remote_code="./model.py",  
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
    device="cuda:0",
)



# 设置音频目录
wav_dir = "/mnt/f/2025外语学院数据/ylx/一班前测/一班前测cut"
result_file = "result_ysx_before_b.txt"


# 递归获取所有.wav文件
wav_files = []
for root, _, files in os.walk(wav_dir):
    for file in files:
        if file.lower().endswith('.wav'):
            wav_files.append(os.path.join(root, file))

wav_files = sorted(wav_files)
#result_file = "result_cxf_processed.txt"

def process_filename(path):
    """提取纯文件名（不含路径和扩展名）"""
    return os.path.splitext(os.path.basename(path))[0]

def process_text(text):
    """后处理文本：只保留字母和'，并转为大写"""
    # 转为大写后过滤非字母和'的字符
    return re.sub(r"[^A-Z ']", "", text.upper())

with open(result_file, "w", encoding="utf-8") as f:
    for idx, wav_path in enumerate(wav_files, 1):
        file_base = process_filename(wav_path)  # 提前处理文件名
        
        try:
            # 语音识别
            res = model.generate(
                input=wav_path,
                cache={},
                language="auto",
                use_itn=True,
                batch_size_s=60,
                merge_vad=True,
                merge_length_s=15,
                beam_size=5,
                hotword_weight=0.3,
            )
            
            # 文本后处理
            raw_text = rich_transcription_postprocess(res[0]["text"])
            clean_text = process_text(raw_text)
            
            # 写入结果
            f.write(f"{file_base}\t{clean_text}\n")
            print(f"处理进度：{idx}/{len(wav_files)} [{file_base}] 完成")

        except Exception as e:
            error_msg = f"处理失败：{str(e)}"
            print(f"错误 {file_base}: {error_msg}")
            f.write(f"{file_base}\t[ERROR] {error_msg}\n")

print(f"处理完成，结果已保存至 {result_file}")
