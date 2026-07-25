# miniJVM

A tiny stack based VM I've been messing around with in Python, loosely modeled after the JVM. It's not real bytecode, just a text format that looks kind of like it, which the interpreter reads and runs.

Started this to understand how stack machines actually work under the hood (locals, operand stack, call frames, all that) and it grew a bit past what I originally planned.

## running it

```
python jvm.py tests/objects.txt
```

Just point it at one of the class files and it executes. There's no build step or anything, it's one file.

## what's implemented

- stack/arithmetic: iconst, iadd, isub, imul, idiv, irem, ineg, dup, pop, swap
- locals: load, store
- comparisons/branches: if_icmpeq, if_icmpne, if_icmplt, if_icmpgt, if_icmple, if_icmpge, ifeq, ifne, iflt, ifgt, ifle, ifge, goto
- objects: new, getfield, putfield, invokevirtual, return, ireturn
- arrays: newarray, arraylength (can't actually read/write individual elements yet)

## the "class files"

They look sort of like this:

```
.class Counter
.field count int
.method increment 0
load 0
load 0
getfield count
iconst 1
iadd
putfield count
return
.endclass
```

`.class` / `.endclass` wraps a class, `.field` declares a field with a type, `.method name numargs` declares a method. Everything else in between is just instructions, one per line.

Jump targets (goto, if_icmpge, etc) are raw instruction indices, not labels, so writing anything with branches by hand is a little painful. Worth fixing at some point.

## tests

`tests/` has a few sample programs - basic arithmetic, an array, and a small object with a counter field that gets incremented through method calls.

## why this exists

Mostly a learning project. Not trying to be spec-compliant or fast, just wanted to actually build one instead of only reading about how they work.
