# Code a library calls instead of carrying (`compile_code_library(...; image_code = :call)`):
# a function whose method instance has code in this Julia's system image becomes a thunk that
# jumps through a slot to the loading process's own code for it, and what only such functions
# reached is left out. The loader fills the slot (`ImageCode`); where that process has no such
# code, the functions that call it aren't bound and run on the JIT.
#
# Julia's own code takes the task's GC stack as an argument (`gcstack_arg`, `swiftself` in the
# Swift calling convention), which the library's code (GPUCompiler's) doesn't: the thunk gets it,
# as the library's code does, and passes it.

const IMAGE_SLOT_PREFIX = "jlimage_"

# whether `c`, compiled into the library as `specfunc`, is code this Julia's system image has:
# the same method instance, returning the same type, with specialized-signature code. (Package
# images aren't: the loading process may not load those packages.)
function in_image(cmi::Core.MethodInstance, ci::Core.CodeInstance, specfunc, kind::Symbol)
    specfunc === nothing && return false
    kind === :specsig || return false
    return CodeLibraryLoader.native_code_instance(cmi, ci.rettype; from = :sysimage) !== nothing
end

# copy the attributes at `from` (0 the result, 1... the parameters) of function `f` to `call`'s at `to`
function copy_call_attributes!(call, f, from::Integer, to::Integer = from)
    n = LLVM.API.LLVMGetAttributeCountAtIndex(f, from)
    n == 0 && return
    attrs = Vector{LLVM.API.LLVMAttributeRef}(undef, n)
    LLVM.API.LLVMGetAttributesAtIndex(f, from, attrs)
    foreach(a -> LLVM.API.LLVMAddCallSiteAttribute(call, to, a), attrs)
end

# the parameters of a specialized signature that come before the GC stack: the returned value's
# memory and its roots
const RETURN_PARAMETERS = ("sret_return", "union_bytes_return", "return_roots")
function return_parameters(f::LLVM.Function)
    n = 0
    for p in LLVM.parameters(f)
        LLVM.name(p) in RETURN_PARAMETERS || break
        n += 1
    end
    return n
end

# the global the library's code gets the GC stack's getter from (`jl_pgcstack_func_slot`)
function pgcstack_getter_slot(mod::LLVM.Module)
    # (a slot GPUCompiler made for it; not Julia's declaration, which GPUCompiler would make a
    # second slot for, under a name already taken)
    for gv in LLVM.globals(mod)
        occursin("gpu_jl_pgcstack_func_slot", LLVM.name(gv)) && return gv
    end
    gv = get(LLVM.globals(mod), "jl_pgcstack_func_slot", nothing)
    gv === nothing || return gv
    gv = LLVM.GlobalVariable(mod, LLVM.PointerType(), "jl_pgcstack_func_slot")
    LLVM.linkage!(gv, LLVM.API.LLVMExternalLinkage)
    return gv
end

# Make `f` a thunk that calls through the slot `gv` the loading process's code for the same
# method instance: its body goes, and with it what only it reached.
function image_thunk!(f::LLVM.Function, gv::LLVM.GlobalVariable)
    mod = LLVM.parent(f)
    # the old body: values used across blocks are replaced first, so that each instruction can go
    blocks = collect(LLVM.blocks(f))
    for bb in blocks, inst in LLVM.instructions(bb)
        LLVM.value_type(inst) isa LLVM.VoidType || LLVM.replace_uses!(inst, LLVM.UndefValue(LLVM.value_type(inst)))
    end
    for bb in blocks
        foreach(LLVM.erase!, reverse(collect(LLVM.instructions(bb))))
    end
    foreach(LLVM.erase!, blocks)
    LLVM.API.LLVMSetPersonalityFn(f, C_NULL)
    ft = LLVM.function_type(f)
    params = collect(LLVM.parameters(f))
    k = return_parameters(f)
    ptr = LLVM.PointerType()
    # Julia's signature: the return parameters, the GC stack, the arguments
    jt = LLVM.FunctionType(LLVM.return_type(ft),
                           [LLVM.value_type.(params[1:k]); ptr; LLVM.value_type.(params[k+1:end])])
    LLVM.@dispose builder = LLVM.IRBuilder() begin
        LLVM.position!(builder, LLVM.at_end(LLVM.BasicBlock(f, "thunk")))
        getter = LLVM.load!(builder, ptr, pgcstack_getter_slot(mod))
        LLVM.alignment!(getter, 8)
        LLVM.metadata(getter)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
        pgcstack = LLVM.call!(builder, LLVM.FunctionType(ptr), getter, LLVM.Value[], "pgcstack")
        code = LLVM.load!(builder, ptr, gv, "image_code")
        LLVM.alignment!(code, 8)
        LLVM.metadata(code)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
        call = LLVM.call!(builder, jt, code, LLVM.Value[params[1:k]; pgcstack; params[k+1:end]])
        LLVM.callconv!(call, LLVM.API.LLVMSwiftCallConv)
        copy_call_attributes!(call, f, 0)
        for i in 1:k
            copy_call_attributes!(call, f, i)
        end
        LLVM.API.LLVMAddCallSiteAttribute(call, k + 1, LLVM.EnumAttribute("swiftself"))
        LLVM.API.LLVMAddCallSiteAttribute(call, k + 1, LLVM.EnumAttribute("nonnull"))
        for i in k+1:length(params)
            copy_call_attributes!(call, f, i, i + 1)
        end
        LLVM.return_type(ft) isa LLVM.VoidType ? LLVM.ret!(builder) : LLVM.ret!(builder, call)
    end
    return f
end

# The slot of an image thunk: private until the module is lowered (GPUCompiler's relocations
# leave a defined global alone), made a library slot by `image_slots!` if any code still uses it.
function image_slot(mod::LLVM.Module, i::Int)
    gv = LLVM.GlobalVariable(mod, LLVM.PointerType(), IMAGE_SLOT_PREFIX * string(i))
    LLVM.initializer!(gv, LLVM.null(LLVM.PointerType()))
    gv.externally_initialized = true # (never folded to its null initializer)
    LLVM.linkage!(gv, LLVM.API.LLVMPrivateLinkage)
    return gv
end

# the image slots still used, made library slots, with their records
function image_slots!(mod::LLVM.Module, targets::Dict{String,CodeLibraryLoader.ImageCode}, windows::Bool)
    records = GPUCompiler.Relocation[]
    used = LLVM.GlobalVariable[]
    for (name, x) in sort!(collect(targets); by = first)
        gv = get(LLVM.globals(mod), name, nothing)
        gv === nothing && continue
        if isempty(LLVM.uses(gv))
            LLVM.erase!(gv)
            continue
        end
        LLVM.linkage!(gv, LLVM.API.LLVMWeakODRLinkage)
        LLVM.visibility!(gv, LLVM.API.LLVMProtectedVisibility)
        windows && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLExportStorageClass)
        push!(used, gv)
        push!(records, GPUCompiler.Relocation(GPUCompiler.SlotSite, name, 0, GPUCompiler.JuliaValueRef(x)))
    end
    isempty(used) || union!(mod.used, used)
    return records
end
