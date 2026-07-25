# miniJVM

A stack-based virtual machine written in Python, modeled on the JVM's execution model — an operand stack, per-call local variable tables, a call stack of frames, and a heap for objects and arrays. I built this to get some real runtime engineering experience: actually implementing how a bytecode interpreter manages execution state, instead of just reading about it.

It doesn't run real Java bytecode. Class files are a plain text format that mirrors the structure of a real `.class` file (classes, fields, methods), but instructions are written as readable mnemonics rather than binary opcodes. Think of it as bytecode you can read and write by hand.

## running it

```
python jvm.py tests/objects.txt
```

Point it at any class file under `tests/` (or one you write yourself) and it parses and executes it top to bottom. Single file, no dependencies, no build step.

## architecture

- **Parser** reads the text class file and builds a class table (fields and method entry addresses) along with one flat instruction stream shared across every class in the file.
- **ExecutionFrame** holds a local variable table, an operand stack, and a program counter — one of these exists per active method call.
- **Interpreter** keeps a call stack of frames and steps through instructions with a dispatch table over opcodes, pushing a new frame on every method invocation and popping it on return.
- **Heap** stores objects and arrays by address, so object references and array references are just integers indexing into it, the same way the JVM treats references as opaque handles.

## instruction set

- stack / arithmetic: `iconst`, `iadd`, `isub`, `imul`, `idiv`, `irem`, `ineg`, `dup`, `pop`, `swap`
- locals: `load`, `store`, `iinc`
- comparisons / branches: `if_icmpeq`, `if_icmpne`, `if_icmplt`, `if_icmpgt`, `if_icmple`, `if_icmpge`, `ifeq`, `ifne`, `iflt`, `ifgt`, `ifle`, `ifge`, `goto`
- objects: `new`, `getfield`, `putfield`, `invokevirtual`, `return`, `ireturn`
- arrays: `newarray`, `arraylength`

## class file format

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

`.class` / `.endclass` wrap a class definition. `.field name type` declares a field. `.method name numargs` declares a method and its argument count. Everything else between those directives is executable instructions, one per line, in the order they run.

## tests

`tests/` has sample programs covering each part of the VM:

- `arithmetic.txt` — stack and arithmetic instructions
- `locals_loop.txt` — local variables and a loop (`load`/`store`/`iinc`/`goto`)
- `branching.txt` — every comparison opcode, both the taken and not-taken paths
- `objects.txt` — object allocation, fields, and instance method calls
- `arrays.txt` — array allocation and length
- `invoke_args.txt` — method calls with real arguments, not just an implicit `this`

## known limitations

- Jump targets (`goto`, `if_icmpge`, etc.) are raw instruction indices rather than labels, so anything with branching has to be addressed by hand when writing a class file.
- Arrays can be allocated and measured but not indexed into yet — there's no `arrayload`/`arraystore` opcode.
- No inheritance, no static fields or methods, no exception handling.

These are the areas I'd extend next if I keep pushing on this.
