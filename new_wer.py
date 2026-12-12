import re
import numpy as np
from collections import defaultdict

# ======================
# 中文标点转换配置
# ======================
chinese_to_english_punct = str.maketrans(
    '，。！？、；“”‘’（）【】《》',
    ',.!?,;""\'\'()[]<>'
)

# ======================
# 评估指标计算函数
# ======================
def cer(r, h):
    """计算字符错误率 (忽略空格)"""
    r = list(r.replace(" ", ""))
    h = list(h.replace(" ", ""))
    
    d = np.zeros((len(r)+1)*(len(h)+1), dtype=np.uint16).reshape((len(r)+1, len(h)+1))
    for i in range(len(r)+1):
        d[i][0] = i
    for j in range(len(h)+1):
        d[0][j] = j
    
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            if r[i-1] == h[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+1)
    
    return d[len(r)][len(h)], len(r)

def wer(r, h):
    """计算词错误率"""
    r = r.split()
    h = h.split()
    
    d = np.zeros((len(r)+1)*(len(h)+1), dtype=np.uint16).reshape((len(r)+1, len(h)+1))
    for i in range(len(r)+1):
        d[i][0] = i
    for j in range(len(h)+1):
        d[0][j] = j
    
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            if r[i-1] == h[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+1)
    
    return d[len(r)][len(h)], len(r)

def calculate_metrics(ref, hyp):
    """计算所有评估指标"""
    wer_errors, wer_total = wer(ref, hyp)
    cer_errors, cer_total = cer(ref, hyp)
    
    ref_words = ref.split()
    hyp_words = hyp.split()
    correct_words = sum(1 for rw, hw in zip(ref_words, hyp_words) if rw == hw)
    
    return {
        'wer': wer_errors / wer_total if wer_total > 0 else 0,
        'cer': cer_errors / cer_total if cer_total > 0 else 0,
        'recall': correct_words / len(ref_words) if len(ref_words) > 0 else 0,
        'exact': 1 if ref == hyp else 0,
        'wer_details': (wer_errors, wer_total),
        'cer_details': (cer_errors, cer_total)
    }

# ======================
# 文件处理函数
# ======================
def extract_file_id(full_id):
    """提取完整的字母数字ID（如YSX0010）"""
    match = re.match(r'([A-Za-z]+\d+)', full_id)
    return match.group(1) if match else None

def process_file_v1(input_file):
    """处理第一个文件"""
    output = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) < 2:
                continue
            file_id, text = parts
            processed_text = text.translate(chinese_to_english_punct)
            output.append((file_id, processed_text))
    return output

def read_file_v2(input_file):
    """读取第二个文件"""
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) < 2:
                continue
            file_id, text = parts
            data.append((file_id, text))
    return data

# ======================
# 主程序
# ======================
def main(file1_path, file2_path, output_path):
    # 处理文件
    file1_data = process_file_v1(file1_path)
    file2_data = read_file_v2(file2_path)
    
    # 建立完整ID映射
    id_map = defaultdict(list)
    for fid, text in file1_data:
        extracted_id = extract_file_id(fid)
        if extracted_id:
            id_map[extracted_id].append((fid, text))
    
    # 初始化统计量
    total_stats = {
        'wer_errors': 0, 'wer_total': 0,
        'cer_errors': 0, 'cer_total': 0,
        'exact_matches': 0, 'total_pairs': 0
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        # 写表头
        f.write("File1_ID\tFile2_ID\tHypothesis\tReference\tWER\tCER\tRecall\tExact_Match\n")
        
        # 处理匹配
        for fid2, ref_text in file2_data:
            extracted_id = extract_file_id(fid2)
            if not extracted_id or extracted_id not in id_map:
                continue
            
            for fid1, hyp_text in id_map[extracted_id]:
                metrics = calculate_metrics(ref_text, hyp_text)
                total_stats['wer_errors'] += metrics['wer_details'][0]
                total_stats['wer_total'] += metrics['wer_details'][1]
                total_stats['cer_errors'] += metrics['cer_details'][0]
                total_stats['cer_total'] += metrics['cer_details'][1]
                total_stats['exact_matches'] += metrics['exact']
                total_stats['total_pairs'] += 1
                
                # 写入结果行
            f.write(f"{fid1}\t{hyp_text}\n{fid}{ref_text}\n"
            f"WER {metrics['wer']:.4f}\t CER {metrics['cer']:.4f}\n"
            f"F1_RECALL {metrics['recall']:.4f}\t ACC{metrics['exact']}\n\n")
    
    # 打印汇总统计
    if total_stats['total_pairs'] > 0:
        print("\n=== 汇总统计 ===")
        print(f"匹配文件对数: {total_stats['total_pairs']}")
        print(f"平均 WER: {total_stats['wer_errors']/total_stats['wer_total']:.4f} "
              f"(错误: {total_stats['wer_errors']}/{total_stats['wer_total']})")
        print(f"平均 CER: {total_stats['cer_errors']/total_stats['cer_total']:.4f} "
              f"(错误: {total_stats['cer_errors']}/{total_stats['cer_total']})")
        print(f"完全匹配率: {total_stats['exact_matches']/total_stats['total_pairs']:.4f} "
              f"({total_stats['exact_matches']}/{total_stats['total_pairs']})")
    else:
        print("没有找到匹配的文件对")

if __name__ == "__main__":
     file1_path =  "/mnt/f/2025外语学院数据/new_data/stu_speech/ysx/后测/后测/实验组（视听法）/merged_output.txt"
     file2_path = "result_ysx_before_b.txt"
     output_path = "result_ysx_before_b.tsv"
     main(file1_path, file2_path, output_path)


# import re
# import numpy as np
# from collections import defaultdict

# # ======================
# # 中文标点转换配置
# # ======================
# chinese_to_english_punct = str.maketrans(
#     '，。！？、；“”‘’（）【】《》',
#     ',.!?,;""\'\'()[]<>'
# )

# # ======================
# # 评估指标计算函数 (更新版)
# # ======================
# def cer(r, h):
#     """
#     计算字符错误率 (Character Error Rate)
#     :param r: 参考字符串
#     :param h: 识别结果字符串
#     :return: (错误数, 参考字符数)
#     """
#     r = list(r.replace(" ", ""))  # CER通常不考虑空格
#     h = list(h.replace(" ", ""))
    
#     # 初始化编辑距离矩阵
#     d = np.zeros((len(r)+1)*(len(h)+1), dtype=np.uint16).reshape((len(r)+1, len(h)+1))
#     for i in range(len(r)+1):
#         d[i][0] = i
#     for j in range(len(h)+1):
#         d[0][j] = j
    
#     # 计算编辑距离
#     for i in range(1, len(r)+1):
#         for j in range(1, len(h)+1):
#             if r[i-1] == h[j-1]:
#                 d[i][j] = d[i-1][j-1]
#             else:
#                 substitute = d[i-1][j-1] + 1
#                 insert = d[i][j-1] + 1
#                 delete = d[i-1][j] + 1
#                 d[i][j] = min(substitute, insert, delete)
    
#     return d[len(r)][len(h)], len(r)

# def wer(r, h):
#     """
#     计算词错误率 (Word Error Rate)
#     :param r: 参考文本（已分词）
#     :param h: 识别结果文本（已分词）
#     :return: (错误数, 参考词数)
#     """
#     r = r.split()
#     h = h.split()
    
#     # 初始化编辑距离矩阵
#     d = np.zeros((len(r)+1)*(len(h)+1), dtype=np.uint16).reshape((len(r)+1, len(h)+1))
#     for i in range(len(r)+1):
#         d[i][0] = i
#     for j in range(len(h)+1):
#         d[0][j] = j
    
#     # 计算编辑距离
#     for i in range(1, len(r)+1):
#         for j in range(1, len(h)+1):
#             if r[i-1] == h[j-1]:
#                 d[i][j] = d[i-1][j-1]
#             else:
#                 substitute = d[i-1][j-1] + 1
#                 insert = d[i][j-1] + 1
#                 delete = d[i-1][j] + 1
#                 d[i][j] = min(substitute, insert, delete)
    
#     return d[len(r)][len(h)], len(r)

# def calculate_metrics(ref, hyp):
#     """计算WER、CER、召回率和句准确率"""
#     # 计算WER
#     wer_errors, wer_total = wer(ref, hyp)
#     wer_rate = wer_errors / wer_total if wer_total > 0 else 0
    
#     # 计算CER
#     cer_errors, cer_total = cer(ref, hyp)
#     cer_rate = cer_errors / cer_total if cer_total > 0 else 0
    
#     # 计算召回率
#     ref_words = ref.split()
#     hyp_words = hyp.split()
#     correct_words = sum(1 for rw, hw in zip(ref_words, hyp_words) if rw == hw)
#     recall = correct_words / len(ref_words) if len(ref_words) > 0 else 0
    
#     # 句准确率
#     exact_match = 1 if ref == hyp else 0
    
#     return {
#         'wer': wer_rate,
#         'cer': cer_rate,
#         'recall': recall,
#         'exact': exact_match,
#         'wer_details': (wer_errors, wer_total),
#         'cer_details': (cer_errors, cer_total)
#     }

# # ======================
# # 文件处理函数 (保持不变)
# # ======================
# def process_file_v1(input_file):
#     """处理第一个文件：转换中文标点"""
#     output = []
#     with open(input_file, 'r', encoding='utf-8') as f:
#         for line in f:
#             parts = line.strip().split(maxsplit=1)
#             if len(parts) < 2:
#                 continue
#             file_id, text = parts
#             processed_text = text.translate(chinese_to_english_punct)
#             output.append((file_id, processed_text))
#     return output

# def read_file_v2(input_file):
#     """读取第二个文件"""
#     data = []
#     with open(input_file, 'r', encoding='utf-8') as f:
#         for line in f:
#             parts = line.strip().split(maxsplit=1)
#             if len(parts) < 2:
#                 continue
#             file_id, text = parts
#             data.append((file_id, text))
#     return data

# # ======================
# # 主程序 (更新统计方式)
# # ======================
# def main(file1_path, file2_path, output_path):
#     # 处理第一个文件
#     file1_data = process_file_v1(file1_path)
    
#     # 读取第二个文件
#     file2_data = read_file_v2(file2_path)
    
#     # 建立ID映射（提取数字部分）
#     id_map = defaultdict(list)
#     for fid, text in file1_data:
#         # match = re.search(r'\d+', fid)
#         # if match:
#         #     num_id = match.group()
#         #     id_map[num_id].append((fid, text))
#         id_map[fid].append((fid, text))
    

	
#     # 匹配处理
#     matched_pairs = []
#     total_wer_errors = 0
#     total_wer_words = 0
#     total_cer_errors = 0
#     total_cer_chars = 0
#     total_exact = 0
    
# 	for fid, ref_text in file2_data:
#         if fid in id_map:
#             for (fid1, hyp_text) in id_map[fid]:	
	
	
	
#     with open(output_path, 'w', encoding='utf-8') as f:
#         # 写表头
#         f.write("File1_ID\tFile2_ID\tHypothesis\tReference\tWER\tCER\tRecall\tExact_Match\n")
        
#         for fid, ref_text in file2_data:
#             match = re.search(r'\d+', fid)
#             if not match:
#                 continue
#             num_id = match.group()
            
#             if num_id in id_map:
#                 for (fid1, hyp_text) in id_map[num_id]:
#                     metrics = calculate_metrics(ref_text, hyp_text)
                    
#                     # 累加统计量
#                     wer_errors, wer_total = metrics['wer_details']
#                     cer_errors, cer_total = metrics['cer_details']
                    
#                     total_wer_errors += wer_errors
#                     total_wer_words += wer_total
#                     total_cer_errors += cer_errors
#                     total_cer_chars += cer_total
#                     total_exact += metrics['exact']
                    
#                     # 写入结果行
#                     f.write(f"{fid1}\t{hyp_text}\n {fid}{ref_text}\n"
#                             f"WER {metrics['wer']:.4f}\t CER {metrics['cer']:.4f}\n"
#                             f" F1_RECALL {metrics['recall']:.4f}\t ACC{metrics['exact']}\n\n")
    
#     # 计算汇总统计
#     if total_wer_words > 0 or total_cer_chars > 0:
#         avg_wer = total_wer_errors / total_wer_words if total_wer_words > 0 else 0
#         avg_cer = total_cer_errors / total_cer_chars if total_cer_chars > 0 else 0
#         exact_rate = total_exact / len(matched_pairs) if len(matched_pairs) > 0 else 0
        
#         print("\n汇总统计结果:")
#         print(f"总词数: {total_wer_words}")
#         print(f"总字符数: {total_cer_chars}")
#         print(f"平均 WER: {avg_wer:.4f} (错误数: {total_wer_errors})")
#         print(f"平均 CER: {avg_cer:.4f} (错误数: {total_cer_errors})")
#         print(f"句准确率: {exact_rate:.4f} ({total_exact}/{len(matched_pairs)})")
#     else:
#         print("没有匹配到任何数据")

# if __name__ == "__main__":
#     file1_path =  "/mnt/f/2025外语学院数据/new_data/stu_speech/ly/后测文件/对照组（传统听说法）/merged_output.txt"
#     file2_path = "result_ly_after_a.txt"
#     output_path = "result_ly_after_a.tsv"
#     main(file1_path, file2_path, output_path)



