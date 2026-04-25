import os
import glob
import numpy as np

def clean_entity_id(ent_str):
    """
    清洗实体ID：处理像 http://www.wikidata.org/entity/Q370252 这样的长链接
    提取出核心的 Q370252，方便与图片文件夹名对齐
    """
    if "wikidata.org/entity/" in ent_str:
        return ent_str.split('/')[-1]
    if "dbpedia.org/resource/" in ent_str:
        return ent_str.split('/')[-1]
    return ent_str

def inspect_mmkg(base_dir):
    print("="*70)
    print("📊 MMKG 数据集模态质量与对齐深度审计报告")
    print("="*70)
    
    datasets = ['DB15K', 'MKG-W', 'MKG-Y']
    
    for ds in datasets:
        ds_dir = os.path.join(base_dir, ds)
        if not os.path.exists(ds_dir): continue
            
        print(f"\n🎯 数据集: {ds}")
        print("-" * 50)
        
        # 1. 统计图结构 (Triples)
        triples_dir = os.path.join(ds_dir, 'triples')
        graph_entities = set()
        graph_relations = set()
        num_triples = 0
        
        if os.path.exists(triples_dir):
            for f in glob.glob(os.path.join(triples_dir, '*.txt')):
                with open(f, 'r', encoding='utf-8') as txt:
                    for line in txt:
                        p = line.strip().split('\t')
                        if len(p) >= 3:
                            graph_entities.add(clean_entity_id(p[0]))
                            graph_relations.add(p[1])
                            graph_entities.add(clean_entity_id(p[2]))
                            num_triples += 1

        # 2. 统计文本模态 (Text)
        text_dir = os.path.join(ds_dir, 'text')
        text_entities = set()
        if os.path.exists(text_dir):
            for f in glob.glob(os.path.join(text_dir, '*.txt')):
                with open(f, 'r', encoding='utf-8') as txt:
                    for line in txt:
                        p = line.strip().split('\t')
                        if len(p) >= 2:
                            text_entities.add(clean_entity_id(p[0]))

        # 3. 统计图像模态 (Image 1-to-N)
        img_dir = os.path.join(ds_dir, 'images')
        img_entities = set()
        img_counts =[]
        if os.path.exists(img_dir):
            for root, dirs, files in os.walk(img_dir):
                imgs =[f for f in files if f.lower().endswith(('.jpg','.jpeg','.png','.gif'))]
                if imgs:
                    folder_name = clean_entity_id(os.path.basename(root))
                    img_entities.add(folder_name)
                    img_counts.append(len(imgs))

        # 4. 计算指标与覆盖率
        num_ent = len(graph_entities)
        print(f"🔹 结构规模:")
        print(f"   - 实体 (Entities) : {num_ent}")
        print(f"   - 关系 (Relations): {len(graph_relations)}")
        print(f"   - 三元组 (Triples): {num_triples}")
        
        if num_ent == 0:
            print("   ⚠️ 警告: 未读取到有效的三元组数据！")
            continue

        # 文本覆盖率
        text_intersection = graph_entities.intersection(text_entities)
        text_cov = len(text_intersection) / num_ent * 100
        print(f"🔹 文本模态:")
        print(f"   - 提供文本的实体数: {len(text_entities)}")
        print(f"   - 严格对齐覆盖率  : {text_cov:.2f}% ({len(text_intersection)}/{num_ent})")
        
        # 图像覆盖率
        img_intersection = graph_entities.intersection(img_entities)
        img_cov = len(img_intersection) / num_ent * 100
        print(f"🔹 图像模态:")
        print(f"   - 提供图片的实体数: {len(img_entities)}")
        print(f"   - 严格对齐覆盖率  : {img_cov:.2f}% ({len(img_intersection)}/{num_ent})")
        if img_counts:
            print(f"   - 多图现象 (1-to-N): 平均 {np.mean(img_counts):.2f} 张/实体 (最多 {np.max(img_counts)} 张, 最少 {np.min(img_counts)} 张)")

if __name__ == "__main__":
    BASE_DIR = "/root/autodl-tmp/datasets/xiaoyu_mmkg/raw"
    inspect_mmkg(BASE_DIR)
