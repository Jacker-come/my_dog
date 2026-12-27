"""Construct a new typed config while preserving explicit MJLab field values."""
from dataclasses import fields


def typed(cls, original, **updates):
    params = {f.name:getattr(original,f.name) for f in fields(cls)
              if f.init and hasattr(original,f.name)}
    return cls(**{**params, **updates})
