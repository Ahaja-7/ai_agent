import ast
import operator


# 허용된 연산자만 정의하여 eval() 없이 안전하게 계산
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}


def _safe_eval(node):
    """AST 노드를 재귀적으로 순회하며 허용된 연산만 실행합니다."""
    if isinstance(node, ast.Constant):  # 숫자 리터럴
        return node.value
    elif isinstance(node, ast.BinOp):   # 이항 연산 (예: 1 + 2)
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"허용되지 않은 연산자: {op_type}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _ALLOWED_OPERATORS[op_type](left, right)
    elif isinstance(node, ast.UnaryOp):  # 단항 연산 (예: -1)
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"허용되지 않은 연산자: {op_type}")
        operand = _safe_eval(node.operand)
        return _ALLOWED_OPERATORS[op_type](operand)
    else:
        raise ValueError(f"허용되지 않은 표현식: {type(node)}")


def calculator(expression: str) -> str:
    """수학 표현식을 안전하게 계산합니다. eval() 대신 AST 파싱을 사용합니다."""
    try:
        tree = ast.parse(expression.strip(), mode='eval')
        result = _safe_eval(tree.body)
        return str(result)
    except ZeroDivisionError:
        return "오류: 0으로 나눌 수 없습니다"
    except ValueError as e:
        return f"오류: {e}"
    except Exception:
        return "계산 오류: 올바른 수식을 입력해주세요"


def search_web(query: str) -> str:
    """웹 검색을 수행합니다."""
    return f"{query} 검색 결과 (예시)"