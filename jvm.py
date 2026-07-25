import sys

class Instruction:
    def __init__(self, opcode, operand):
        self.opcode = opcode
        self.operand = operand

class Stack:
    def __init__(self):
        self.stack = []

    def push(self, value):
        self.stack.append(value)

    def peek(self):
        if not self.size() > 0:
            print("stack underflow")
            sys.exit()
        return self.stack[-1]

    def pop(self):
        if not self.size() > 0:
            print("stack underflow")
            sys.exit()
        return self.stack.pop()

    def display(self):
        print(self.stack)

    def size(self):
        return len(self.stack)

class Parser:
    @staticmethod
    def __get_instruction_lines(filename):
        instruction_lines = []
        with open(filename) as file:
            for line in file:
                if line.strip():
                    instruction_lines.append(line.strip())
        return instruction_lines
    
    @staticmethod
    def __fill_class_table(instruction_lines, program):
        instructions = []
        i = 0
        while i < len(instruction_lines):
            if instruction_lines[i].startswith(".class"):
                _, class_name = instruction_lines[i].split()
                methods = {}
                fields = {}
                i += 1
                while(not instruction_lines[i].startswith(".endclass")):
                    if instruction_lines[i].startswith(".field"):
                        _, field, field_type = instruction_lines[i].split()
                        fields[field] = field_type
                        i += 1
                    elif instruction_lines[i].startswith(".method"):
                        instruction_line = instruction_lines[i].removeprefix(".method").strip().split()
                        label = instruction_line[0]
                        num_arguments = int(instruction_line[1]) if len(instruction_line) > 1 else 0
                        method_definition = MethodDefinition(label, len(instructions), num_arguments)
                        methods[label] = method_definition
                        i += 1
                    else:
                        instructions.append(instruction_lines[i])
                        i += 1
                class_definition = ClassDefinition(class_name, fields, methods)
                program.class_table[class_name] = class_definition
            i += 1
        return instructions

    @staticmethod
    def parse(filename, program):
        instruction_lines = Parser.__get_instruction_lines(filename)
        instructions = Parser.__fill_class_table(instruction_lines, program)
        for instruction in instructions:
            instruction_split = instruction.split(maxsplit=1)
            opcode = instruction_split[0]
            operand = instruction_split[1] if len(instruction_split) > 1 else ""
            program.instructions.append(Instruction(opcode, operand))

class ClassDefinition:
    def __init__(self, name, fields, methods):
        self.name = name
        self.fields = fields
        self.methods = methods

class MethodDefinition:
    def __init__(self, name, address, num_arguments):
        self.name = name
        self.address = address
        self.num_arguments = num_arguments

class LocalVariableTable:
    def __init__(self):
        self.table = [0] * 256
    
    def put(self, index, value):
        if index < 256 and index >= 0:
            self.table[index] = value
        else:
            print("invalid index")
            sys.exit()
    
    def get(self, index):
        if index < 256 and index >= 0:
            return self.table[index]
        else:
            print("invalid index")
            sys.exit()


class ExecutionFrame:
    def __init__(self):
        self.local_variable_table = LocalVariableTable()
        self.operand_stack = Stack()
        self.program_counter = 0

class Program:
    def __init__(self):
        self.instructions = []
        self.class_table = {}

class Object:
    def __init__(self, class_definition, fields):
        self.class_definition = class_definition
        self.fields = fields

    def put_field(self, field, value):
        if field in self.fields:
            self.fields[field] = value
        else:
            print("field doesn't exist")
            sys.exit()

    def get_field(self, field):
        if field in self.fields:
            return self.fields[field]
        else:
            print("field doesn't exist")
            sys.exit()

    def get_class_definition(self):
        return self.class_definition
    
    def get_fields_metadata(self):
        return self.class_definition.fields
    
    def get_methods(self):
        return self.class_definition.methods
    
class Array:
    def __init__(self, type, length):
        self.type = type
        self.length = length
        if type == "int":
            self.array = [0] * length
        elif type == "boolean":
            self.array = [False] * length
        elif type == "string":
            self.array = [None] * length
        else:
            self.array = [None] * length
    
    def put(self, index, value):
        if index >= 0 and index < self.length:
            self.array[index] = value
        else:
            print("invalid array index")
            sys.exit()

    def get(self, index):
        if index >= 0 and index < self.length:
            return self.array[index]
        else:
            print("invalid array index")
            sys.exit()

    def get_length(self):
        return self.length
        
    
class Heap:
    def __init__(self):
        self.objects = []
        self.highest_address = -1
    
    def allocate(self, object):
        self.objects.append(object)
        self.highest_address += 1
        return self.highest_address

    def get_object(self, address):
        if address < 0 or address > self.highest_address:
            print("invalid heap address")
            sys.exit()
        return self.objects[address]

class Interpreter:
    def __init__(self, filename):
        self.heap = Heap()
        execution_frame = ExecutionFrame()
        self.program = Program()
        Parser.parse(filename, self.program)
        main_found = False
        for key in self.program.class_table.keys():
            class_definition = self.program.class_table.get(key)
            methods_list = class_definition.methods
            if "main" in methods_list:
                if main_found:
                    print("main method not found! shutting down vm...")
                    sys.exit() 
                execution_frame.program_counter = methods_list.get("main").address
                main_found = True
        self.call_stack = Stack()
        self.current_frame = execution_frame
        self.call_stack.push(execution_frame)
    
    def execute(self):
        instruction = self.program.instructions[self.current_frame.program_counter]
        match instruction.opcode:
            case "iconst":
                operand = int(instruction.operand)
                self.current_frame.operand_stack.push(operand)
                self.current_frame.program_counter += 1
            case "iadd":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                result = operand_one + operand_two
                self.current_frame.operand_stack.push(result)
                self.current_frame.program_counter += 1
            case "isub":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                result = operand_two - operand_one
                self.current_frame.operand_stack.push(result)
                self.current_frame.program_counter += 1
            case "imul":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                result = operand_one * operand_two
                self.current_frame.operand_stack.push(result)
                self.current_frame.program_counter += 1
            case "idiv":
                operand_one = self.current_frame.operand_stack.pop()
                if operand_one:
                    operand_two = self.current_frame.operand_stack.pop()
                    result = operand_two // operand_one
                    self.current_frame.operand_stack.push(result)
                    self.current_frame.program_counter += 1
                else:
                    print("division by zero")
                    sys.exit()
            case "irem":
                operand_one = self.current_frame.operand_stack.pop()
                if operand_one:
                    operand_two = self.current_frame.operand_stack.pop()
                    result = operand_two % operand_one
                    self.current_frame.operand_stack.push(result)
                    self.current_frame.program_counter += 1
                else:
                    print("division by zero (remainder operation)")
                    sys.exit()
            case "ineg":
                operand = self.current_frame.operand_stack.pop()
                result = -operand
                self.current_frame.operand_stack.push(result)
                self.current_frame.program_counter += 1
            case "dup":
                result = self.current_frame.operand_stack.peek()
                self.current_frame.operand_stack.push(result)
                self.current_frame.program_counter += 1
            case "pop":
                self.current_frame.operand_stack.pop()
                self.current_frame.program_counter += 1
            case "swap":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                self.current_frame.operand_stack.push(operand_one)
                self.current_frame.operand_stack.push(operand_two)
                self.current_frame.program_counter += 1
            case "store":
                location = int(instruction.operand)
                operand = self.current_frame.operand_stack.pop()
                self.current_frame.local_variable_table.put(location, operand)
                self.current_frame.program_counter += 1
            case "load":
                location = int(instruction.operand)
                operand = self.current_frame.local_variable_table.get(location)
                self.current_frame.operand_stack.push(operand)
                self.current_frame.program_counter += 1
            case "if_icmpeq":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                if operand_one == operand_two:
                    self.current_frame.program_counter = int(instruction.operand)
                else:
                    self.current_frame.program_counter += 1
            case "if_icmpne":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                if operand_one != operand_two:
                    self.current_frame.program_counter = int(instruction.operand)
                else:
                    self.current_frame.program_counter += 1
            case "if_icmplt":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                if operand_two < operand_one:
                    self.current_frame.program_counter = int(instruction.operand)
                else:
                    self.current_frame.program_counter += 1
            case "if_icmpgt":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                if operand_two > operand_one:
                    self.current_frame.program_counter = int(instruction.operand)
                else:
                    self.current_frame.program_counter += 1
            case "if_icmple":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                if operand_two <= operand_one:
                    self.current_frame.program_counter = int(instruction.operand)
                else:
                    self.current_frame.program_counter += 1
            case "if_icmpge":
                operand_one = self.current_frame.operand_stack.pop()
                operand_two = self.current_frame.operand_stack.pop()
                if operand_two >= operand_one:
                    self.current_frame.program_counter = int(instruction.operand)
                else:
                    self.current_frame.program_counter += 1
            case "print":
                operand = self.current_frame.operand_stack.peek()
                print(operand)
                self.current_frame.program_counter += 1
            case "goto":
                destination = int(instruction.operand)
                self.current_frame.program_counter = destination
            case "ifeq":
                destination = int(instruction.operand)
                if self.current_frame.operand_stack.pop() == 0:
                    self.current_frame.program_counter = destination
                else:
                    self.current_frame.program_counter += 1
            case "ifne":
                destination = int(instruction.operand)
                if self.current_frame.operand_stack.pop() != 0:
                    self.current_frame.program_counter = destination
                else:
                    self.current_frame.program_counter += 1
            case "iflt":
                destination = int(instruction.operand)
                if self.current_frame.operand_stack.pop() < 0:
                    self.current_frame.program_counter = destination
                else:
                    self.current_frame.program_counter += 1
            case "ifgt":
                destination = int(instruction.operand)
                if self.current_frame.operand_stack.pop() > 0:
                    self.current_frame.program_counter = destination
                else:
                    self.current_frame.program_counter += 1
            case "ifle":
                destination = int(instruction.operand)
                if self.current_frame.operand_stack.pop() <= 0:
                    self.current_frame.program_counter = destination
                else:
                    self.current_frame.program_counter += 1
            case "ifge":
                destination = int(instruction.operand)
                if self.current_frame.operand_stack.pop() >= 0:
                    self.current_frame.program_counter = destination
                else:
                    self.current_frame.program_counter += 1
            case "iinc":
                index_and_value = instruction.operand.split()
                index = int(index_and_value[0])
                value = int(index_and_value[1])
                self.current_frame.local_variable_table.put(index, self.current_frame.local_variable_table.get(index) + value)
                self.current_frame.program_counter += 1
            case "halt":
                self.current_frame.program_counter = len(self.program.instructions)
            case "nop":
                self.current_frame.program_counter += 1
            case "invokevirtual":
                method_info = instruction.operand.strip().split()
                method_name = method_info[0]
                num_arguments = int(method_info[1]) if len(method_info) > 1 else 0
                new_execution_frame = ExecutionFrame()
                for i in range(num_arguments, -1, -1):
                    new_execution_frame.local_variable_table.put(i, self.current_frame.operand_stack.pop())
                object_address = new_execution_frame.local_variable_table.get(0)
                if object_address is None:
                    print("object address doesn't exist")
                object = self.heap.get_object(object_address)
                methods = object.get_methods()
                if method_name not in methods:
                    print("method not found")
                    sys.exit()
                self.current_frame.program_counter += 1
                new_execution_frame.program_counter = methods[method_name].address
                self.call_stack.push(new_execution_frame)
                self.current_frame = new_execution_frame
            case "invokestatic":
                return
            case "new":
                class_name = instruction.operand
                if class_name not in self.program.class_table:
                    print("class does not exist")
                    sys.exit()
                class_definition = self.program.class_table[class_name]
                fields = {}
                for field in class_definition.fields:
                    field_type = class_definition.fields[field]
                    if field_type == "int":
                        fields[field] = 0
                    if field_type == "string":
                        fields[field] = ""
                    if field_type == "boolean":
                        fields[field] = False
                    if field_type.endswith("[]"):
                        fields[field] = None
                    if field_type in self.program.class_table:
                        fields[field] = None
                object = Object(class_definition, fields)
                address = self.heap.allocate(object)
                self.current_frame.operand_stack.push(address)
                self.current_frame.program_counter += 1
            case "putfield":
                field = instruction.operand
                value = self.current_frame.operand_stack.pop()
                object_address = self.current_frame.operand_stack.pop()
                if object_address is None:
                    print("object address doesn't exist")
                    sys.exit()
                object = self.heap.get_object(object_address)
                if object is None:
                    print("null object reference")
                    sys.exit()
                object.put_field(field, value)
                self.current_frame.program_counter += 1
            case "getfield":
                field = instruction.operand
                object_address = self.current_frame.operand_stack.pop()
                if object_address is None:
                    print("object address doesn't exist")
                    sys.exit()
                object = self.heap.get_object(object_address)
                if object is None:
                    print("null object reference")
                    sys.exit()
                self.current_frame.operand_stack.push(object.get_field(field))
                self.current_frame.program_counter += 1
            case "newarray":
                type = instruction.operand
                length = self.current_frame.operand_stack.pop()
                array = Array(type, length)
                address = self.heap.allocate(array)
                self.current_frame.operand_stack.push(address)
                self.current_frame.program_counter += 1
            case "arraylength":
                address = self.current_frame.operand_stack.pop()
                array = self.heap.get_object(address)
                self.current_frame.operand_stack.push(array.get_length())
                self.current_frame.program_counter += 1
            case "return":
                self.call_stack.pop()
                if self.call_stack.size() > 0:
                    self.current_frame = self.call_stack.peek()
            case "ireturn":
                return_value = self.call_stack.pop().operand_stack.pop()
                if self.call_stack.size() > 0:
                    self.current_frame = self.call_stack.peek()
                    self.current_frame.operand_stack.push(return_value)
            case _:
                print(f"unsupported opcode: {instruction.opcode}")
                sys.exit()



def main():
    filename = sys.argv[1]
    print("Starting miniJVM....")
    vm = Interpreter(filename)
    print("Beginning execution...")
    while (vm.call_stack.size() > 0 and vm.current_frame.program_counter < len(vm.program.instructions)):
        vm.execute()
    print("Shutting down miniJVM...")
    
if __name__ == "__main__":
    main()
