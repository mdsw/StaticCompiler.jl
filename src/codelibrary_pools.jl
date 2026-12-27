# Allocation pool offsets in code libraries. Julia's code generation passes `jl_gc_small_alloc`
# the byte offset of an allocation pool in the thread state (`jl_tls_states_t`), a constant
# from the C headers of the Julia that compiles. Its layout differs between machines (the
# thread state's cache-line alignment is 128 bytes on Apple silicon and 64 elsewhere, which
# moves the pools by 192 bytes) and can change between Julia builds. So a code library reads
# each pool offset from a slot, which the loading process fills from its own Julia.

const SMALL_ALLOC = ("ijl_gc_small_alloc", "jl_gc_small_alloc")
const POOL_OFFSET_PREFIX = "jl_gc_pool_offset_"

"""
    pool_offset_slots!(mod, windows) -> Vector{GPUCompiler.Relocation}

Replace the constant pool offset of every `jl_gc_small_alloc` call in `mod` with a load from a
slot, one per object size, and return the slots' records. A slot's target is
`CGlobalRef(:jl_gc_pool_offset_<size>)`, which names no C global of the runtime:
[`code_library_slot_word`](@ref) resolves it.
"""
function pool_offset_slots!(mod::LLVM.Module, windows::Bool)
    records = GPUCompiler.Relocation[]
    slots = Dict{Int,LLVM.GlobalVariable}()
    i64 = LLVM.Int64Type()
    for name in SMALL_ALLOC
        f = get(LLVM.functions(mod), name, nothing)
        f === nothing && continue
        for use in collect(LLVM.uses(f))
            call = LLVM.user(use)
            where = call isa LLVM.Instruction ? LLVM.name(LLVM.parent(LLVM.parent(call))) : "?"
            (call isa LLVM.CallInst && LLVM.called_operand(call) == f) ||
                error("$name is used other than by a call, in $where")
            args = LLVM.arguments(call)
            offset, size = args[2], args[3]
            (offset isa LLVM.ConstantInt && size isa LLVM.ConstantInt) ||
                error("$name with a pool offset or size that isn't a constant, in $where")
            osize = convert(Int, size)
            gv = get!(slots, osize) do
                slot = POOL_OFFSET_PREFIX * string(osize)
                gv = LLVM.GlobalVariable(mod, i64, slot)
                LLVM.initializer!(gv, LLVM.null(i64))
                gv.externally_initialized = true
                LLVM.linkage!(gv, LLVM.API.LLVMWeakODRLinkage)
                LLVM.visibility!(gv, LLVM.API.LLVMProtectedVisibility)
                windows && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLExportStorageClass)
                push!(records, GPUCompiler.Relocation(GPUCompiler.SlotSite, slot, 0,
                                                      GPUCompiler.CGlobalRef(Symbol(slot))))
                gv
            end
            LLVM.@dispose builder = LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.before(call))
                word = LLVM.load!(builder, i64, gv, "pool_offset")
                LLVM.alignment!(word, 8)
                LLVM.metadata(word)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
                LLVM.API.LLVMSetOperand(call, 1, LLVM.trunc!(builder, word, LLVM.value_type(offset)))
            end
        end
    end
    isempty(slots) || union!(mod.used, collect(values(slots)))
    return records
end

"""
    code_library_slot_word(target) -> UInt

The word that belongs in a slot of a [`CodeLibrary`](@ref), in the current Julia process: an
allocation pool offset for `CGlobalRef(:jl_gc_pool_offset_<size>)`, which Julia's code
generation itself gets from `jl_gc_classify_pools`; otherwise what
`GPUCompiler.resolve_relocation_target` gives.
"""
function code_library_slot_word(target::GPUCompiler.CGlobalRef)
    s = String(target.symbol)
    if target.library === nothing && target.offset == 0 && startswith(s, POOL_OFFSET_PREFIX)
        return UInt(pool_offset(parse(Int, s[ncodeunits(POOL_OFFSET_PREFIX)+1:end])))
    end
    return GPUCompiler.resolve_relocation_target(target)
end
code_library_slot_word(target::GPUCompiler.JuliaValueRef) = GPUCompiler.resolve_relocation_target(target)

# The offset of the pool for objects of `osize` bytes (the tag included) in this process's
# thread state. Refused if this Julia has no pool of that size: its size classes differ from
# those of the Julia that compiled the library.
function pool_offset(osize::Int)
    o = Ref{Cint}(0)
    offset = ccall(:jl_gc_classify_pools, Cint, (Csize_t, Ptr{Cint}), osize - sizeof(Ptr{Cvoid}), o)
    (offset >= 0 && o[] == osize) || error("This Julia has no allocation pool for $osize-byte objects")
    return Int(offset)
end
