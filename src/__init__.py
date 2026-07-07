"""Loan Default Prediction - source package.

This package implements the ML system for the SE4ML Assignment I using a
Pipe-and-Filter (Pipeline) architecture combined with a Layered (Client-Server)
serving architecture backed by a lightweight Model Registry.

Modules
-------
config              : central configuration (paths, feature schema, constants).
data_ingestion      : Pipeline Stage 1 - synthetic loan dataset generation/load.
data_preprocessing  : Pipeline Stage 2 - cleaning + feature transformation.
train               : Pipeline Stage 3 - model training + registry persistence.
evaluate            : Pipeline Stage 4 - metrics + evaluation charts.
inference           : Serving layer - load registered model and score applicants.
app                 : Layered entrypoint / CLI orchestrating the stages.
"""

__version__ = "1.0.0"
