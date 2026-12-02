# FastAPI Deep Dive — Notes

## 1. Express vs FastAPI: Parameter Access

| | Express | FastAPI |
|---|---|---|
| Path params | `req.params.id` | Function arg matching `{id}` in route |
| Query params | `req.query.q` | Function arg NOT in route path (scalar type) |
| Body | `req.body` | Pydantic model type in signature |
| Type conversion | Manual (all strings) | Automatic (via type hints) |
| Validation | Manual / library | Built-in (Pydantic) |

Express hands you a raw `req` object. FastAPI uses **signature introspection** to auto-inject.

---

## 2. How FastAPI Classifies Parameters (at startup)

Resolution order for each function argument:

1. **Name matches `{placeholder}` in route string** → **Path**
2. **Type is a Pydantic `BaseModel`** → **Body**
3. **Everything else (scalar: `int`, `str`, `bool`, etc.)** → **Query**

It's a simple string equality check: `arg_name in path_param_names`.

```python
@app.get("/items/{item_id}")
async def read_item(item_id: int, skip: int = 0):
#              ^^^^^^^               ^^^^
#  "item_id" == "item_id" → PATH
#  "skip" not in route    → QUERY
```

**Gotcha:** Case-sensitive. `Item_ID` ≠ `item_id` → silently becomes query param.

Override with explicit annotations: `Path(alias="item_id")`, `Query()`, etc.

---

## 3. `Annotated` — What It Actually Does

`Annotated[int, Body()]` is **PEP 593** (Python typing), not FastAPI-specific.

- **Does NOT extract or parse anything at runtime.**
- It's a **sticky note**: "look in the BODY, expect an `int`."
- FastAPI reads it at startup via `get_type_hints(include_extras=True)` + `get_args()`.
- Without FastAPI, Python ignores the metadata entirely.

```python
# Old style (still works)
importance: int = Body()

# New style (recommended)
importance: Annotated[int, Body()]

# With default (old style forces * separator)
repeat_at: Annotated[time | None, Body()] = None
```

---

## 4. Pydantic Models = Auto Body

No annotation needed. If the type is a `BaseModel` subclass, FastAPI treats it as body.

| Params in signature | Expected JSON body |
|---|---|
| `item: Item, user: User` | `{"item": {...}, "user": {...}}` |
| `item: Item` (single) | `{...}` (the model itself, flat) |
| `item: Annotated[Item, Body(embed=True)]` | `{"item": {...}}` (forced wrapper) |

**Why the difference:** Multiple body params need keys to disambiguate. Single param = no ambiguity = no wrapper. `embed=True` for API consistency (format won't change if you add params later).

---

## 5. Files & `multipart/form-data`

`File()` changes the `Content-Type` from `application/json` to `multipart/form-data`.

```
POST /files/ HTTP/1.1
Content-Type: multipart/form-data; boundary=----WebKitFormBoundary...

------WebKitFormBoundary...
Content-Disposition: form-data; name="file"; filename="photo.jpg"
Content-Type: image/jpeg

<binary bytes>
------WebKitFormBoundary...--
```

Client sends via:
```bash
curl -X POST http://localhost:8000/files/ -F "file=@photo.jpg"
```

**Cannot mix** JSON body and `File()`/`Form()` in the same request.

---

## 6. MIME Types — `application/json` Explained

Format: `category/specific-format`

| Category | Meaning | Examples |
|---|---|---|
| `text` | Human-readable | `text/html`, `text/plain` |
| `image` / `audio` / `video` | Media | `image/png`, `audio/mpeg` |
| **`application`** | **Structured data for a program to process** | `application/json`, `application/pdf`, `application/zip` |
| `multipart` | Multiple parts in one message | `multipart/form-data` |

`application/json` ≠ "an app called JSON." It means "structured data for a program."

---

## 7. `response_model` vs Return Type

They serve **different audiences**:

| | `-> UserDB` (return type) | `response_model=UserOut` |
|---|---|---|
| Audience | Editor, mypy, you | FastAPI runtime + Swagger |
| Purpose | Honest type annotation | Serialization gate |
| Runtime effect | **None** | Filters, validates, coerces, documents |

Execution order:
```
1. Your function runs → returns full UserDB (in memory)
2. FastAPI intercepts the return value
3. Runs through response_model=UserOut → strips fields
4. Client receives filtered JSON
```

`response_model` is the **only** gate between your function's return and the wire.

---

## 8. `response_model_exclude_unset=True`

Drops fields that were **never explicitly assigned** (fell back to defaults).

| Flag | Drops field if... |
|---|---|
| `exclude_unset=True` | key was **not in the input dict** (used default) |
| `exclude_defaults=True` | value **equals** the default (even if explicitly set) |
| `exclude_none=True` | value **is** `None` |

**Use case:** PATCH endpoints — client sends `{"name": "New"}`, response should only show `{"name": "New"}`, not all the untouched fields.

---

## 9. Dependencies & `dependency_overrides`

A **dependency** = a function FastAPI calls automatically and injects its return value.

```python
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/items/{item_id}")
async def read_item(item_id: int, db: Annotated[Session, Depends(get_db)]):
    ...
```

**Override for testing:**
```python
def override_get_db():
    return TestingSession()

app.dependency_overrides[get_db] = override_get_db
#  key = original function, value = replacement
```

FastAPI's resolver checks: "is this function in `dependency_overrides`?" → if yes, call the override. One line swaps the entire dependency tree.

---

## 10. `Depends` vs `Body`/`Query` — What the Name Means

| Annotation | Param name means |
|---|---|
| `Depends(func)` | Just a **local variable**. Rename it to `x`, `foo`, `_` — doesn't matter. |
| `Body()` / `Query()` / `Path()` / `Header()` | The **key** FastAPI searches for in that source. |

`Depends` = "call this function, give me the result."
`Body`/`Query`/etc. = "look for a key named [param_name] in [source]."

---

## Core Mental Model

> FastAPI reads your function signature at **startup**, classifies each param by type and name (model → body, scalar → query, name match → path), and at **request time** extracts, validates, and injects the values. `response_model` is a post-return serialization gate that filters/validates before the client sees anything. `Depends` is just "call this function, give me the result." `Annotated` is the mechanism for attaching instructions to types.