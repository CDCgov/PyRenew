I will commit and push edited files to GitHub myself - do not commit or push unless I tell you to.

Functions, classes, and packages designs should be straightforward.
The code needs to be clean and human-readable and human-maintainable.
Factor repeated computation into general functions.
Avoid overly general and extensible frameworks.

In most cases, backwards compatibility is not a concern.

coding style: always use MyPy type hints.
all functions should have a docstring; public-facing API functions should be user-focussed.
users and developers want to know what the function does, not design details.
inline comments only for critical, non-obvious details.

Design and implementation plans should be written in plain style.
describe math in terms of python computation.
Established industry terms are fine: middleware, dependency injection, race condition, memoization, migration, feature flag.
Do NOT coin figurative labels for things — no "barrel", "rail", "seam", "shim", "spine", "surface", "hydrate", or similar.
Name the thing by what it literally is.
Say "a file that re-exports everything from the folder", not "a barrel".
Say "a check that runs before the request reaches the handler", not "a gate".
Say "a rule that keeps X and Y consistent", not "a rail".
If a term isn't one I'd find in official docs for the language, framework, or tool we're using, don't use it.
Never introduce a term and then keep using it as if we'd agreed on it.
If a concept needs a name, describe it and ask me what to call it.
