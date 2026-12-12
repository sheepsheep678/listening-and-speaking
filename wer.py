import re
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
def calculate_metrics(ref, hyp):
    """计算WER、CER、召回率和句准确率"""
    ref_words = ref.split()
    hyp_words = hyp.split()
    ref_chars = list(ref)
    hyp_chars = list(hyp)

    # 词级编辑距离
    wer_matrix = [[0]*(len(hyp_words)+1) for _ in range(len(ref_words)+1)]
    for i in range(len(ref_words)+1):
        wer_matrix[i][0] = i
    for j in range(len(hyp_words)+1):
        wer_matrix[0][j] = j

    for i in range(1, len(ref_words)+1):
        for j in range(1, len(hyp_words)+1):
            cost = 0 if ref_words[i-1] == hyp_words[j-1] else 1
            wer_matrix[i][j] = min(
                wer_matrix[i-1][j] + 1,    # 删除
                wer_matrix[i][j-1] + 1,    # 插入
                wer_matrix[i-1][j-1] + cost # 替换
            )

    # 字符级编辑距离
    cer_matrix = [[0]*(len(hyp_chars)+1) for _ in range(len(ref_chars)+1)]
    for i in range(len(ref_chars)+1):
        cer_matrix[i][0] = i
    for j in range(len(hyp_chars)+1):
        cer_matrix[0][j] = j

    for i in range(1, len(ref_chars)+1):
        for j in range(1, len(hyp_chars)+1):
            cost = 0 if ref_chars[i-1] == hyp_chars[j-1] else 1
            cer_matrix[i][j] = min(
                cer_matrix[i-1][j] + 1,
                cer_matrix[i][j-1] + 1,
                cer_matrix[i-1][j-1] + cost
            )

    # 计算指标
    wer = wer_matrix[-1][-1] / len(ref_words) if len(ref_words) > 0 else 0
    cer = cer_matrix[-1][-1] / len(ref_chars) if len(ref_chars) > 0 else 0
    
    correct_words = sum(1 for r, h in zip(ref_words, hyp_words) if r == h)
    recall = correct_words / len(ref_words) if len(ref_words) > 0 else 0
    
    exact_match = 1 if ref == hyp else 0

    return {
        'wer': wer,
        'cer': cer,
        'recall': recall,
        'exact': exact_match
    }

# ======================
# 文件处理函数
# ======================
def process_file_v1(input_file):
    """处理第一个文件：转换中文标点"""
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
    # 处理第一个文件
    file1_data = process_file_v1(file1_path)
    
    # 读取第二个文件
    file2_data = read_file_v2(file2_path)
    
    # 建立ID映射（提取数字部分）
    id_map = defaultdict(list)
    for fid, text in file1_data:
        # match = re.search(r'\d+', fid)
        # if match:
        #     num_id = match.group()
        #     id_map[num_id].append((fid, text))
        id_map[fid].append((fid, text))
    
    # 匹配处理
    matched_pairs = []
    for fid, ref_text in file2_data:
        if fid in id_map:
            for (fid1, hyp_text) in id_map[fid]:
                metrics = calculate_metrics(ref_text, hyp_text)
                matched_pairs.append({
                    'file1_id': fid1,
                    'file2_id': fid,
                    'hyp_text': hyp_text,
                    'ref_text': ref_text,
                    'metrics': metrics
                })
        
        # match = re.search(r'\d+', fid)
        # if not match:
        #     continue
        # num_id = match.group()
        
        # if num_id in id_map:
        #     for (fid1, hyp_text) in id_map[num_id]:
        #         metrics = calculate_metrics(ref_text, hyp_text)
        #         matched_pairs.append({
        #             'file1_id': fid1,
        #             'file2_id': fid,
        #             'hyp_text': hyp_text,
        #             'ref_text': ref_text,
        #             'metrics': metrics
        #         })
    
    # 写入结果文件
    total_metrics = {
        'wer': 0,
        'cer': 0,
        'recall': 0,
        'exact': 0,
        'count': len(matched_pairs)
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        # 写表头
        f.write("File1_ID\tFile2_ID\tHypothesis\tReference\tWER\tCER\tRecall\tExact_Match\n")
        
        # 写每行数据
        for pair in matched_pairs:
            m = pair['metrics']
            f.write(f"{pair['file1_id']}\t{pair['file2_id']}\t"
                    f"{pair['hyp_text']}\t{pair['ref_text']}\t"
                    f"{m['wer']:.4f}\t{m['cer']:.4f}\t"
                    f"{m['recall']:.4f}\t{m['exact']}\n")
            
            # 汇总统计
            total_metrics['wer'] += m['wer']
            total_metrics['cer'] += m['cer']
            total_metrics['recall'] += m['recall']
            total_metrics['exact'] += m['exact']
    
    # 计算平均值
    if total_metrics['count'] > 0:
        avg_metrics = {
            'avg_wer': total_metrics['wer'] / total_metrics['count'],
            'avg_cer': total_metrics['cer'] / total_metrics['count'],
            'avg_recall': total_metrics['recall'] / total_metrics['count'],
            'exact_rate': total_metrics['exact'] / total_metrics['count']
        }
        
        print("\n汇总统计结果:")
        print(f"平均 WER: {avg_metrics['avg_wer']:.4f}")
        print(f"平均 CER: {avg_metrics['avg_cer']:.4f}")
        print(f"平均召回率: {avg_metrics['avg_recall']:.4f}")
        print(f"句准确率: {avg_metrics['exact_rate']:.4f}")
    else:
        print("没有匹配到任何数据")

# ======================
# 运行程序
# ======================
if __name__ == "__main__":
    file1_path = "/mnt/f/2025外语学院数据/new_data/stu_speech/ysx/后测/后测/实验组（视听法）/merged_output.txt"  # 第一个文件路径
    file2_path = "result_ysx_after_b.txt"          # 第二个文件路径
    output_path = "result_ysx_after_b.tsv"
    main(file1_path, file2_path, output_path)
