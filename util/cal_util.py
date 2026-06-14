from util.attack import load_data
import time





"""计算运行时间"""
def cal_time(func):
    """装饰器函数，用于计算函数执行时间"""
    def wrapper(*args, **kwargs):
        start_time = time.time()  # 记录开始时间
        result = func(*args, **kwargs)  # 执行被装饰的函数
        end_time = time.time()  # 记录结束时间
        total_time = end_time - start_time  # 计算总耗时
        print(f"\n所有epoch训练完成，总耗时: {total_time:.2f}秒 ({total_time/60:.2f}分钟)")
        return result
    return wrapper

"""计算测试防御成功率"""

def test_defense_success_rate(model, test_backdoor, target_label):
    """
    测试模型在后门样本上的防御成功率
    """
    model.eval()
    correct = 0
    total = len(test_backdoor)

    # 获取预测结果
    results = model.predict(test_backdoor)

    for i, res in enumerate(results):
        # 防御成功条件：预测不为目标标签
        if res['prediction'] != target_label:
            correct += 1

    success_rate = correct / total
    certified_rate = sum([1 for r in results if r.get('certified_robust', False)]) / total

    # print(f"防御成功率: {success_rate:.2%}")
    # print(f"认证鲁棒率: {certified_rate:.2%}")
    return success_rate



