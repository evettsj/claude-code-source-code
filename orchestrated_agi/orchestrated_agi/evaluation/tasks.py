"""Built-in benchmark tasks for the evaluation harness."""

from .models import TaskSpec

BENCHMARK_TASKS: list[TaskSpec] = [
    TaskSpec(
        id="math_compound_interest",
        description="Calculate the compound interest on $1000 at 5% annual rate for 10 years. Show the formula and final amount.",
        category="math",
        expected_keywords=["1628", "compound", "interest"],
        timeout_seconds=60,
    ),
    TaskSpec(
        id="math_fibonacci",
        description="Write a Python function to compute the first 10 Fibonacci numbers and print them.",
        category="coding",
        expected_keywords=["fibonacci", "0", "1", "1", "2", "3", "5", "8"],
        timeout_seconds=90,
    ),
    TaskSpec(
        id="code_factorial",
        description="Write and execute Python code that computes 10! (10 factorial). Show the result.",
        category="coding",
        expected_keywords=["3628800"],
        timeout_seconds=60,
    ),
    TaskSpec(
        id="fs_write_read",
        description="Write the text 'Hello from OrchestratedAGI!' to a file called hello.txt in the workspace, then read it back.",
        category="filesystem",
        expected_keywords=["Hello from OrchestratedAGI", "hello.txt"],
        timeout_seconds=60,
    ),
    TaskSpec(
        id="research_python_version",
        description="Search the web to find the current latest stable version of Python. What is it?",
        category="research",
        expected_keywords=["python", "3."],
        timeout_seconds=120,
    ),
    TaskSpec(
        id="math_area_circle",
        description="Calculate the area of a circle with radius 7.5 meters. Use π ≈ 3.14159.",
        category="math",
        expected_keywords=["176", "circle", "area"],
        timeout_seconds=60,
    ),
    TaskSpec(
        id="knowledge_ml_explain",
        description="Explain the difference between supervised and unsupervised machine learning in 3-4 sentences.",
        category="knowledge",
        expected_keywords=["supervised", "unsupervised", "label"],
        timeout_seconds=90,
    ),
    TaskSpec(
        id="code_list_comprehension",
        description="Write Python code to create a list of squares of numbers from 1 to 10 using a list comprehension, then execute it.",
        category="coding",
        expected_keywords=["1", "4", "9", "16", "25", "36", "49", "64", "81", "100"],
        timeout_seconds=60,
    ),
    TaskSpec(
        id="math_percentage",
        description="What is 17.5% of 840? Show your calculation.",
        category="math",
        expected_keywords=["147"],
        timeout_seconds=45,
    ),
    TaskSpec(
        id="fs_list_workspace",
        description="List all files currently in the workspace directory.",
        category="filesystem",
        expected_keywords=["workspace", "DIR", "FILE"],
        timeout_seconds=45,
    ),
]
