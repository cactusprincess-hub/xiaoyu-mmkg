import os
from collections import Counter

def scout_sibling_folders(base_dir, exclude_folder="MM-GRAPH"):
    print("=" * 60)
    print(f"🕵️‍♀️ 开始探测与 [{exclude_folder}] 同级的其他神秘文件夹...")
    print(f"📂 目标雷达扫描区域: {base_dir}")
    print("=" * 60)

    if not os.path.exists(base_dir):
        print(f"❌ 目录不存在: {base_dir}")
        return

    # 获取所有同级目录
    items = os.listdir(base_dir)
    folders =[f for f in items if os.path.isdir(os.path.join(base_dir, f)) and f != exclude_folder]

    if not folders:
        print(f"\n✨ 太干净了！除了 {exclude_folder}，没有任何其他文件夹。")
        return

    for folder in folders:
        folder_path = os.path.join(base_dir, folder)
        
        file_types = Counter()
        total_files = 0
        total_dirs = 0
        sample_files = {
            "features":[], # .pt, .pth, .npy
            "texts": [],    # .txt, .json, .csv
            "images":[],   # .jpg, .png
            "archives":[]  # .zip, .tar, .rar
        }

        # 遍历该文件夹下的所有子目录和文件
        for root, dirs, files in os.walk(folder_path):
            total_dirs += len(dirs)
            total_files += len(files)
            
            for f in files:
                ext = os.path.splitext(f)[1].lower()
                ext = ext if ext else "无后缀"
                file_types[ext] += 1
                
                # 收集少量样例文件，用于给用户直观感受
                if ext in ['.pt', '.pth', '.npy'] and len(sample_files["features"]) < 2:
                    sample_files["features"].append(f)
                elif ext in['.txt', '.json', '.jsonl'] and len(sample_files["texts"]) < 2:
                    sample_files["texts"].append(f)
                elif ext in ['.jpg', '.png', '.jpeg'] and len(sample_files["images"]) < 2:
                    sample_files["images"].append(f)
                elif ext in['.zip', '.tar', '.rar', '.gz'] and len(sample_files["archives"]) < 2:
                    sample_files["archives"].append(f)

        print(f"\n📁 【神秘文件夹】: {folder}")
        print(f"  ├─ 内部子目录数 : {total_dirs} 个")
        print(f"  ├─ 内部文件总数 : {total_files} 个")
        
        if total_files > 0:
            print("  ├─ 📦 核心物料分布 (Top 5):")
            for ext, count in file_types.most_common(5):
                print(f"  │    - {ext:<8} : {count} 个")
            
            print("  └─ 🏷️ 典型文件抽样 (帮你判断它是干啥的):")
            if sample_files["texts"]:
                print(f"       [文本/结构] -> {', '.join(sample_files['texts'])}")
            if sample_files["features"]:
                print(f"       [张量/特征] -> {', '.join(sample_files['features'])}")
            if sample_files["images"]:
                print(f"       [原始图像]  -> {', '.join(sample_files['images'])}")
            if sample_files["archives"]:
                print(f"[压缩包]    -> {', '.join(sample_files['archives'])}")
        else:
            print("  └─ (这是一个空文件夹)")

if __name__ == "__main__":
    # 指向你的工作根目录
    BASE_DIR = "/root/autodl-tmp/datasets/xiaoyu_mmkg"
    scout_sibling_folders(BASE_DIR)