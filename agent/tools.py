
def calculator(expression: str):
    try:
        return str(eval(expression))
    except:
        return "계산 오류"


def search_web(query: str):
    return f"{query} 검색 결과 (예시)"