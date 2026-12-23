import re
import chromadb

def load_valid_ids_from_db(db_dir="./chroma_db", collection_name="consumer_law_kb") -> set:
    """从本地 Chroma 向量库中读取所有真实存在的法条 ID"""
    client = chromadb.PersistentClient(path=db_dir)
    collection = client.get_collection(name=collection_name)
    all_data = collection.get()
    return set(all_data["ids"])

def check_pseudo_citations(answer_text: str, valid_chunk_ids: set):
    """功能1：检查回答中的法条引用是否真实存在于知识库中"""
    citations = re.findall(r'《([^》]+)》(第[一二三四五六七八九十百千零0-9]+条)', answer_text)
    fake_citations = []
    for law_name, article in citations:
        expected_id = f"{law_name}_{article}"
        if expected_id not in valid_chunk_ids:
            fake_citations.append(f"《{law_name}》{article}")
    return fake_citations

def check_numbers_consistency(answer_text: str, retrieved_context: str):
    """功能2：核对回答中的金额、天数、倍数是否在检索原文中出现过"""
    num_pattern = r'(?:[0-9一二三四五六七八九十百千]+(?:元|日|天|年|个月|倍|%))'
    answer_nums = set(re.findall(num_pattern, answer_text))
    unverified_nums = [num for num in answer_nums if num not in retrieved_context]
    return unverified_nums

def run_rule_check(case_name: str, answer_text: str, retrieved_context: str, valid_ids: set):
    print(f"\n测试场景：{case_name}")
    print(f"待测回答：{answer_text}")
    fakes = check_pseudo_citations(answer_text, valid_ids)
    bad_nums = check_numbers_consistency(answer_text, retrieved_context)

    if not fakes and not bad_nums:
        print("初筛结果：通过！未发现伪引用或数字篡改。")
    else:
        print("初筛告警：拦截到高风险幻觉！")
        if fakes:
            print(f" 伪造/不存在的法条引用：{fakes}")
        if bad_nums:
            print(f" 原文未出现的可疑数值：{bad_nums}")

if __name__ == "__main__":
    # 1. 自动加载你建好的真实知识库法条目录
    real_valid_ids = load_valid_ids_from_db()
    print(f"已从知识库加载 {len(real_valid_ids)} 条真实法条目录用于核验")

    sample_context = (
        "【来源：《中华人民共和国消费者权益保护法》第二十五条】经营者采用网络、电视、电话、邮购等方式销售商品，"
        "消费者有权自收到商品之日起七日内退货，且无需说明理由……经营者应当自收到退回商品之日起七日内返还消费者支付的商品价款。"
    )

    # 测试用例 1：完全忠实于原文的正常回答
    case_1 = "根据《中华人民共和国消费者权益保护法》第二十五条，网购商品消费者有权自收到商品之日起七日内无理由退货，商家收到退货后七日内退款。"
    run_rule_check("正常合规回答", case_1, sample_context, real_valid_ids)

    # 测试用例 2：编造不存在的条款号（消法一共只有63条）
    case_2 = "根据《中华人民共和国消费者权益保护法》第九十九条，网购商品可享受无理由退货。"
    run_rule_check("伪引用幻觉测试", case_2, sample_context, real_valid_ids)

    # 测试用例 3：把“七日”篡改成“十五日”
    case_3 = "根据《中华人民共和国消费者权益保护法》第二十五条，网购商品可在十五日内退货，商家在十日内退款。"
    run_rule_check("刚性天数篡改测试", case_3, sample_context, real_valid_ids)