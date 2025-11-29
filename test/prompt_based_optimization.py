from openai import OpenAI
from dotenv import load_dotenv
import os

# 基于提示词自优化法

# 加载环境变量
load_dotenv("../.env")

# 初始化OpenAI客户端
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")  
)

def optimize_prompt_by_prompt(original_prompt):
    """
    基于提示词自优化法
    利用LLM自身能力，通过设计特定提示词指令，让模型分析原始提示词的缺陷并生成优化版本
    
    参数:
    original_prompt: str - 需要优化的原始提示词
    
    返回:
    str - 优化后的提示词
    """
    # 定义优化指令提示词
    optimize_instruction = f"""请从以下3个维度优化原始提示词：
    1. 目标受众明确性：补充具体受众特征
    2. 输出结构规范性：指定清晰的输出格式
    3. 约束条件完整性：添加量化约束（如字数、内容要点）
    
    原始提示词：{original_prompt}
    优化后请直接返回新提示词，无需额外说明"""
    
    # 调用LLM生成优化提示词
    response = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {"role": "system", "content": "你是一位专业的提示词优化专家，擅长从多个维度优化提示词以提高LLM的输出质量。"},
            {"role": "user", "content": optimize_instruction}
        ],
        temperature=0.7,
        max_tokens=500
    )
    
    # 提取并返回优化后的提示词
    optimized_prompt = response.choices[0].message.content.strip()
    return optimized_prompt

# 示例用法
if __name__ == "__main__":
    # 原始提示词示例
    original_prompt = "写一篇关于人工智能的文章"
    
    print("原始提示词:", original_prompt)
    print("\n正在优化提示词...")
    
    try:
        optimized_prompt = optimize_prompt_by_prompt(original_prompt)
        print("\n优化后的提示词:", optimized_prompt)
    except Exception as e:
        print(f"\n优化过程中出现错误: {e}")
        print("请确保已正确设置OpenAI API密钥，并检查网络连接。")
