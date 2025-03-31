from setuptools import setup, find_packages

setup(
    name="src",
    version="0.0.1",
    packages=["src", "experiments"],
    description="Reusable code for models and experimentation",
    author="Tiago, Vasconcelos Afonso",
    author_email="tiago-afonso@t-online.de",
    install_requires=[
        "tensorflow",
        "numpy",
        "scipy",
        "matplotlib",
        "tqdm",
        "GitPython",
        "mlflow",
        "optuna",
        "databricks-sdk",
        "python-dotenv",
    ],
)
