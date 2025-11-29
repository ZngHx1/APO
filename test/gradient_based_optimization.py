import torch
from transformers import BertTokenizer, BertForSequenceClassification

# 注意：需要安装autoprompt库
# pip install autoprompt

# 基于梯度优化提示词法


# 尝试导入AutoPrompt，如果失败则给出安装提示
try:
    from autoprompt import AutoPrompt
except ImportError:
    print("错误：未安装autoprompt库，请运行 pip install autoprompt 进行安装")
    print("注意：autoprompt库需要PyTorch和transformers库的支持")
    exit(1)

def gradient_based_prompt_optimization():
    """
    梯度优化提示词法（AutoPrompt）的核心实现
    将提示词优化转化为离散优化问题，通过梯度下降算法搜索最优提示词模板
    适用于分类、问答等有明确标签任务的自动化提示词设计
    
    返回:
    str - 优化后的提示词
    """
    try:
        # 1. 初始化基础模型与分词器
        model_name = "bert-base-uncased"
        tokenizer = BertTokenizer.from_pretrained(model_name)
        base_model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2  # 二分类任务：正面/负面情感
        )
        
        print("=== 1. 模型与分词器初始化完成 ===")
        
        # 2. 定义任务与AutoPrompt配置
        ap = AutoPrompt(
            model=base_model,
            tokenizer=tokenizer,
            task_type="classification",  # 任务类型：分类
            num_virtual_tokens=5,  # 待优化的虚拟token数量（即提示词长度）
            placeholder="<X>",  # 输入文本占位符
            label_map={0: "负面", 1: "正面"}  # 标签映射
        )
        
        print("=== 2. AutoPrompt配置完成 ===")
        
        # 3. 准备训练数据集（情感分析示例）
        train_data = [
            ("这部电影剧情紧凑，演员演技超棒", 1),  # 正面情感
            ("服务态度差，体验很糟糕", 0),        # 负面情感
            ("画面特效震撼，值得推荐", 1),        # 正面情感
            ("商品质量差，与描述不符", 0),        # 负面情感
            ("音乐动人，剧情感人至深", 1),        # 正面情感
            ("物流太慢，包装破损", 0)             # 负面情感
        ]
        
        # 拆分文本与标签
        train_texts = [text for text, label in train_data]
        train_labels = [label for text, label in train_data]
        
        print("=== 3. 训练数据集准备完成 ===")
        
        # 4. 执行提示词优化训练
        print("=== 4. 开始执行提示词优化训练 ===")
        optimal_prompt = ap.optimize(
            train_texts=train_texts,
            train_labels=train_labels,
            epochs=15,  # 训练轮次
            lr=0.005,   # 学习率
            batch_size=2,  # 批次大小
            logging_steps=5  # 每5步打印训练日志
        )
        
        print("=== 5. 提示词优化训练完成 ===")
        
        # 5. 输出优化结果
        print("=== 梯度优化提示词结果 ===")
        print(f"最优提示词：{optimal_prompt}")
        
        # 6. 测试优化后提示词的效果
        print("\n=== 6. 测试优化后提示词的效果 ===")
        test_texts = [
            "这家餐厅味道不错，环境也很好",
            "手机用了两天就死机，太失望了"
        ]
        
        for text in test_texts:
            # 构建带优化提示词的输入
            prompt_input = f"{optimal_prompt} {text}"
            inputs = tokenizer(prompt_input, return_tensors="pt", padding=True, truncation=True)
            outputs = base_model(**inputs)
            pred_label = torch.argmax(outputs.logits, dim=1).item()
            print(f"\n测试文本：{text}")
            print(f"带提示词输入：{prompt_input}")
            print(f"预测情感：{ap.label_map[pred_label]}")
        
        return optimal_prompt
        
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        print("请确保已正确安装所有依赖库，并检查网络连接。")
        return None

# 测试入口（可直接运行）
if __name__ == "__main__":
    print("=== 梯度优化提示词法（AutoPrompt）示例 ===")

    
    optimal_prompt = gradient_based_prompt_optimization()
    
    if optimal_prompt:
        print(f"\n最终优化提示词：{optimal_prompt}")
