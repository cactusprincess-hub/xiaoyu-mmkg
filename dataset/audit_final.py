import os
import glob
import json

class DatasetAuditor:
    """消除套娃后的终极数据集审计脚本"""
    def __init__(self, base_dir):
        self.base_dir = base_dir
        self.report = {}

    def audit(self):
        print("="*60)
        print("🔬 开始最终数据集深度定标 (Post-Cleanup Audit)...")
        print("="*60)
        
        datasets =['DB15K', 'MKG-W', 'MKG-Y', 'MM-GRAPH/mm-codex-s', 'MM-GRAPH/mm-codex-m']
        
        for ds in datasets:
            ds_path = os.path.join(self.base_dir, ds)
            if not os.path.exists(ds_path):
                print(f"❌ 目录未找到: {ds_path}")
                continue
                
            ds_name = os.path.basename(ds)
            print(f"\n📂 正在审计: {ds_name}")
            self.report[ds_name] = {
                "entities": set(), "relations": set(),
                "has_text": False, "has_image": False, "has_label": False,
                "triple_format": "Unknown", "files":[]
            }
            
            # 1. 扫描所有文件
            for root, _, files in os.walk(ds_path):
                for f in files:
                    rel_path = os.path.relpath(os.path.join(root, f), ds_path)
                    if len(self.report[ds_name]["files"]) < 5: 
                        self.report[ds_name]["files"].append(rel_path)
                    
                    # 探测图片
                    if f.lower().endswith(('.jpg', '.png')):
                        self.report[ds_name]["has_image"] = True
            
            # 2. 探测三元组与实体/关系数量
            self._audit_triples(ds_name, ds_path)
            
            # 3. 探测独立文本描述
            self._audit_texts(ds_name, ds_path)
            
            # 4. 探测 Label (节点分类任务特有)
            self._audit_labels(ds_name, ds_path)
            
            self._print_ds_report(ds_name)

    def _audit_triples(self, ds_name, ds_path):
        """解析三元组格式并统计实体/关系"""
        triple_files =['train.txt', 'DB15K_EntityTriples.txt', 'YAGO15K_EntityTriples.txt']
        target_file = None
        
        for tf in triple_files:
            p = os.path.join(ds_path, tf)
            if os.path.exists(p):
                target_file = p
                break
                
        if target_file:
            with open(target_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if not lines: return
                
                # 采样格式
                sample = lines[0].strip()
                parts = sample.split('\t')
                if len(parts) >= 3:
                    self.report[ds_name]["triple_format"] = f"h \\t r \\t t (e.g., '{parts[0]}' \\t '{parts[1]}' \\t '{parts[2]}')"
                else:
                    self.report[ds_name]["triple_format"] = f"Custom: {sample}"
                
                # 统计数量
                for line in lines:
                    p = line.strip().split('\t')
                    if len(p) >= 3:
                        self.report[ds_name]["entities"].update([p[0], p[2]])
                        self.report[ds_name]["relations"].add(p[1])

    def _audit_texts(self, ds_name, ds_path):
        """检查是否有独立的文本模态文件"""
        text_files = glob.glob(os.path.join(ds_path, "*desc*")) + glob.glob(os.path.join(ds_path, "*text*"))
        if text_files:
            self.report[ds_name]["has_text"] = True
            return
            
        raw_dir = os.path.join(self.base_dir, "MKG-W-Y-raw_data")
        if os.path.exists(raw_dir):
            for f in os.listdir(raw_dir):
                if ds_name in f and ('desc' in f.lower() or 'text' in f.lower()):
                    self.report[ds_name]["has_text"] = True
                    return

    def _audit_labels(self, ds_name, ds_path):
        """检查是否存在节点分类的 Label"""
        label_files = glob.glob(os.path.join(ds_path, "*label*"))
        if label_files:
            self.report[ds_name]["has_label"] = True

    def _print_ds_report(self, ds_name):
        r = self.report[ds_name]
        print(f"  ├─ 实体数量 (Entities) : {len(r['entities']) if r['entities'] else '未找到三元组'}")
        print(f"  ├─ 关系数量 (Relations): {len(r['relations']) if r['relations'] else '未找到三元组'}")
        print(f"  ├─ 文本模态 (Text)     : {'✅ 存在' if r['has_text'] else '❌ 缺失 (或需从外部解压)'}")
        print(f"  ├─ 图像模态 (Image)    : {'✅ 存在 (1-to-N 格式)' if r['has_image'] else '❌ 缺失 (或打包在 .tar 中)'}")
        print(f"  ├─ 节点标签 (Label)    : {'✅ 存在 (NC 任务)' if r['has_label'] else '❌ 无 (KGC / LP 任务)'}")
        print(f"  ├─ 三元组格式 (Format) : {r['triple_format']}")
        print(f"  └─ 文件分布示例        : {', '.join(r['files'])}...")

if __name__ == "__main__":
    BASE_DIR = "/root/autodl-tmp/datasets/xiaoyu_mmkg"
    auditor = DatasetAuditor(BASE_DIR)
    auditor.audit()
