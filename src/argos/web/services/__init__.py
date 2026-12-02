"""Service layer for the Argos web module.

Services are pure-async functions that take an ``AsyncSession`` plus
keyword args and return plain dataclasses. They never touch
``tech_items.briefed_at`` — a legacy column the retired Slack briefing
wrote (ARG-136); nothing writes it since ARG-322.
"""
