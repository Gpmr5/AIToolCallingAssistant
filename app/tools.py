from dataclasses import dataclass
from inspect import isawaitable
from datetime import date, datetime, timedelta
import operator
from math import isfinite
from typing import Annotated, Callable, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Calculation(Arguments):
    operation: Literal["add", "subtract", "multiply", "divide"]
    left: Annotated[float, Field(ge=-1e12, le=1e12, allow_inf_nan=False)]
    right: Annotated[float, Field(ge=-1e12, le=1e12, allow_inf_nan=False)]


class DateShift(Arguments):
    start_date: Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
    days: Annotated[int, Field(ge=-3650, le=3650)]


class LocalTime(Arguments):
    timezone: Literal["Asia/Ulaanbaatar", "UTC", "Asia/Tokyo"]


def calculate(args: Calculation):
    functions = {
        "add": operator.add, "subtract": operator.sub,
        "multiply": operator.mul, "divide": operator.truediv,
    }
    value = functions[args.operation](args.left, args.right)
    if not isfinite(value):
        raise ArithmeticError("Non-finite result")
    return {"value": value}


def shift_date(args: DateShift):
    shifted = date.fromisoformat(args.start_date) + timedelta(days=args.days)
    return {"date": shifted.isoformat()}


def get_local_time(args: LocalTime):
    return {"timezone": args.timezone, "local_time": datetime.now(ZoneInfo(args.timezone)).isoformat(timespec="seconds")}


@dataclass(frozen=True)
class Tool:
    description: str
    arguments: type[Arguments]
    handler: Callable
    requires_confirmation: bool = False

    def schema(self, name: str):
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": self.description,
                "parameters": self.arguments.model_json_schema(),
            },
        }


TOOLS = {
    "calculate": Tool("Perform one arithmetic operation on two numbers.", Calculation, calculate),
    "shift_date": Tool("Add a signed number of calendar days to a YYYY-MM-DD date.", DateShift, shift_date),
    "get_local_time": Tool("Return the current local time in the requested timezone.", LocalTime, get_local_time),
}


SourceStatus = Literal["source_timeout", "source_unavailable", "source_invalid_response", "source_not_found"]


class SourceError(Exception):
    def __init__(self, status: SourceStatus):
        super().__init__(status)
        self.status = status


class ExecutionResult(BaseModel):
    tool: str
    status: SourceStatus | Literal["ok", "pending_confirmation", "unknown_tool", "permission_denied", "invalid_arguments", "execution_error"]
    output: dict | None = None


async def execute(
    name: str, arguments: object, permitted: frozenset[str], registry: dict[str, Tool]
) -> ExecutionResult:
    tool = registry.get(name)
    if tool is None:
        return ExecutionResult(tool=name, status="unknown_tool")
    if name not in permitted:
        return ExecutionResult(tool=name, status="permission_denied")
    try:
        validated = tool.arguments.model_validate(arguments)
    except ValidationError:
        return ExecutionResult(tool=name, status="invalid_arguments")
    try:
        output = tool.handler(validated)
        if isawaitable(output):
            output = await output
        status = "pending_confirmation" if tool.requires_confirmation else "ok"
        return ExecutionResult(tool=name, status=status, output=output)
    except SourceError as error:
        return ExecutionResult(tool=name, status=error.status)
    except (ArithmeticError, ValueError, KeyError):
        return ExecutionResult(tool=name, status="execution_error")
