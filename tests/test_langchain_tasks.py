"""Offline tests for LangChain parser behavior."""
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser

from app.schemas import ClassificationResult


def test_pydantic_output_parser_returns_schema_instance():
    parser = PydanticOutputParser(pydantic_object=ClassificationResult)
    result = parser.parse('{"category":"订单问题","confidence":0.9,"reason":"物流延迟"}')
    assert isinstance(result, ClassificationResult)
    assert result.category == "订单问题"


def test_pydantic_output_parser_rejects_invalid_category():
    parser = PydanticOutputParser(pydantic_object=ClassificationResult)
    with pytest.raises(OutputParserException):
        parser.parse('{"category":"未知","confidence":0.9,"reason":"错误类别"}')
