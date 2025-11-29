from openai import OpenAI
from dotenv import load_dotenv
import os

# 基于迭代反馈优化法

# 加载环境变量
load_dotenv("../.env")

# 初始化OpenAI客户端
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")  
)

def evaluate_output(output, target):
    """
    自定义输出评估函数，返回1-5分评分
    参数:
    output: str - 模型输出内容
    target: dict - 目标要求，包含key_points、format、min_length等
    
    返回:
    int - 1-5分的评分
    """
    score = 0
    # 检查核心要点完整性
    if all(point in output for point in target["key_points"]):
        score += 2
    # 检查格式规范性
    if target["format"] in output:
        score += 1
    # 检查长度达标情况
    if len(output) >= target["min_length"]:
        score += 1
    # 评估语言流畅度（调用LLM辅助）
    fluency_prompt = f"1-5分评估文本流畅度，仅返回分数：{output}"
    fluency_score = int(client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "user", "content": fluency_prompt}],
        max_tokens=1
    ).choices[0].message.content)
    score += min(fluency_score, 1)  # 流畅度最多加1分
    return min(score, 5)

def get_defects(output, target):
    """
    分析输出缺陷并生成反馈
    参数:
    output: str - 模型输出内容
    target: dict - 目标要求
    
    返回:
    str - 缺陷反馈信息
    """
    defects = []
    missing_points = [p for p in target["key_points"] if p not in output]
    if missing_points:
        defects.append(f"缺少核心要点：{', '.join(missing_points)}")
    if target["format"] not in output:
        defects.append(f"格式需包含'{target['format']}'")
    if len(output) < target["min_length"]:
        defects.append(f"长度需≥{target['min_length']}字")
    return "; ".join(defects) if defects else "无明显缺陷"

class SimpleLLMModel:
    """
    LLM模型封装类，适配generate接口
    """
    def generate(self, prompt):
        response = client.chat.completions.create(
            model="qwen-plus",
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content

def iterative_prompt_optimization(initial_prompt, target, model, max_iter=5):
    """
    迭代反馈优化法的核心实现
    参数:
    initial_prompt: str - 初始提示词
    target: dict - 目标要求
    model: SimpleLLMModel - LLM模型实例
    max_iter: int - 最大迭代次数
    
    返回:
    str - 优化后的提示词
    """
    current_prompt = initial_prompt
    for i in range(max_iter):
        output = model.generate(current_prompt)
        score = evaluate_output(output, target)  # 自定义评估函数
        print(f"\n=== 第{i+1}轮迭代 ===")
        print(f"当前提示词：{current_prompt}")
        print(f"模型输出（前100字）：{output[:100]}...")
        print(f"评估得分：{score}/5")
        
        if score >= 4.5:
            print("=== 优化达标，返回最优提示词 ===")
            return current_prompt
        
        # 基于评估结果生成优化提示词
        feedback = f"输出不足：{get_defects(output, target)}"
        optimize_prompt = f"""优化以下提示词使其输出满足目标：
        原始提示词：{current_prompt}
        反馈：{feedback}
        目标：{str(target)}
        仅返回优化后的提示词，无需额外说明"""
        current_prompt = model.generate(optimize_prompt)
    
    print("=== 迭代结束，返回当前最优提示词 ===")
    return current_prompt

# 测试入口（可直接运行）
if __name__ == "__main__":
    test_prompt = "写一篇无线耳机的营销文案"
    test_target = {
        "key_points": ["降噪功能", "续航12小时", "半入耳设计"],
        "format": "分点列出核心卖点",
        "min_length": 150
    }
    
    try:
        llm_model = SimpleLLMModel()
        optimized = iterative_prompt_optimization(test_prompt, test_target, llm_model)
        print(f"\n最终优化提示词：{optimized}")
    except Exception as e:
        print(f"\n运行过程中出现错误: {e}")
        print("请确保已正确设置OpenAI API密钥，并检查网络连接。")
