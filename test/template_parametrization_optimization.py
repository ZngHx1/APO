from langchain_core.prompts import PromptTemplate
from openai import OpenAI
from dotenv import load_dotenv
import os

# 基于模板参数化优化法


# 尝试加载.env文件
load_dotenv("../.env")


# 初始化OpenAI客户端
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")  
)

def simple_param_template():
    """
    简化版参数化模板示例
    核心功能：模板定义 + 参数填充 + 生成
    """
    try:
        # 定义基础模板（含关键参数占位符）
        template = "为{product}写{word_count}字内营销文案，受众{audience}，突出{卖点}"
        
        # 创建模板实例
        prompt_template = PromptTemplate(
            input_variables=["product", "audience", "卖点", "word_count"],
            template=template
        )
        
        # 自动填充参数
        final_prompt = prompt_template.format(
            product="无线耳机",
            audience="年轻上班族",
            卖点="降噪续航12小时",
            word_count=60
        )
        
        # 调用LLM生成结果
        response = client.chat.completions.create(
            model="qwen-plus",
            messages=[{"role": "user", "content": final_prompt}]
        )
        result = response.choices[0].message.content
        
        print("生成提示词：", final_prompt)
        print("\n营销文案：", result)
        return final_prompt, result
    except ImportError as e:
        print(f"错误：未安装LangChain库，请运行 pip install langchain 进行安装")
        print(f"详细错误：{e}")
        return None, None
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        print("请确保已正确设置OpenAI API密钥，并检查网络连接。")
        return None, None

# 测试入口
if __name__ == "__main__":
    print("=== 模板参数化优化法示例 ===")
    simple_param_template()

