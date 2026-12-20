// Copyright 2026 CoderDayton
// SPDX-License-Identifier: GPL-3.0-or-later

#include "translator.h"

#include <cstdlib>
#include <string_view>

namespace nightcap::air {
namespace {

bool FastMathEnabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NIGHTCAP_MOD_FASTMATH");
        if (v == nullptr) return false;
        const std::string_view sv(v);
        return sv == "1" || sv == "true" || sv == "on";
    }();
    return enabled;
}

}  // namespace

void Translator::Instruction(LLVMValueRef instruction) {
    const LLVMTypeRef type = LLVMTypeOf(instruction);
    const bool pointer = LLVMGetTypeKind(type) == LLVMPointerTypeKind;
    const auto operand = [&](unsigned i) { return LLVMGetOperand(instruction, i); };
    switch (LLVMGetInstructionOpcode(instruction)) {
    case LLVMAdd:
    case LLVMSub:
    case LLVMMul:
    case LLVMUDiv:
    case LLVMSDiv:
    case LLVMURem:
    case LLVMSRem:
    case LLVMShl:
    case LLVMLShr:
    case LLVMAShr:
    case LLVMAnd:
    case LLVMOr:
    case LLVMXor:
    case LLVMFAdd:
    case LLVMFSub:
    case LLVMFMul:
    case LLVMFDiv:
    case LLVMFRem: return Define(instruction, Binary(instruction));
    case LLVMFNeg: return Define(instruction, spirv_.Value(spv::Op::OpFNegate, TypeOf(type), {Use(operand(0))}));
    case LLVMICmp:
    case LLVMFCmp: return Define(instruction, Compare(instruction));
    case LLVMTrunc:
    case LLVMZExt:
    case LLVMSExt:
    case LLVMFPToUI:
    case LLVMFPToSI:
    case LLVMUIToFP:
    case LLVMSIToFP: return Define(instruction, Cast(instruction));
    case LLVMBitCast:
        // A pointer's cast is followed when the pointer is used.
        if (!pointer) Define(instruction, Cast(instruction));
        return;
    case LLVMSelect:
        if (pointer) return;
        return Define(instruction, spirv_.Value(spv::Op::OpSelect, TypeOf(type),
                                                {Use(operand(0)), Use(operand(1)), Use(operand(2))}));
    case LLVMExtractElement: {
        const LLVMValueRef index = operand(1);
        const Id vector = Use(operand(0));
        if (LLVMIsAConstantInt(index) != nullptr) {
            const std::uint32_t at = static_cast<std::uint32_t>(LLVMConstIntGetZExtValue(index));
            return Define(instruction, spirv_.Value(spv::Op::OpCompositeExtract, TypeOf(type), {vector, at}));
        }
        return Define(instruction, spirv_.Value(spv::Op::OpVectorExtractDynamic, TypeOf(type), {vector, Use(index)}));
    }
    case LLVMInsertElement: {
        const LLVMValueRef index = operand(2);
        const Id vector = Use(operand(0));
        const Id element = Use(operand(1));
        if (LLVMIsAConstantInt(index) != nullptr) {
            const std::uint32_t at = static_cast<std::uint32_t>(LLVMConstIntGetZExtValue(index));
            return Define(instruction, spirv_.Value(spv::Op::OpCompositeInsert, TypeOf(type), {element, vector, at}));
        }
        return Define(instruction,
                      spirv_.Value(spv::Op::OpVectorInsertDynamic, TypeOf(type), {vector, element, Use(index)}));
    }
    case LLVMShuffleVector: return Define(instruction, Shuffle(instruction));
    case LLVMExtractValue: {
        const std::vector<Id> members = MembersOf(operand(0));
        const unsigned index = LLVMGetNumIndices(instruction) == 1 ? LLVMGetIndices(instruction)[0] : ~0u;
        if (index >= members.size()) return static_cast<void>(Bad("a member taken from inside a nested struct"));
        return Define(instruction, members[index]);
    }
    // Derived when they are used: see PointerOf and MembersOf.
    case LLVMGetElementPtr:
    case LLVMAlloca:
    case LLVMInsertValue:
    case LLVMPHI: return;
    case LLVMLoad:
        if (pointer) return static_cast<void>(Bad("a pointer kept in memory"));
        return Define(instruction, Load(type, PointerOf(operand(0)), 0));
    case LLVMStore: return Store(LLVMTypeOf(operand(0)), Use(operand(0)), PointerOf(operand(1)), 0);
    case LLVMCall: {
        const Id result = Call(instruction);
        if (LLVMGetTypeKind(type) != LLVMVoidTypeKind) Define(instruction, result);
        return;
    }
    default:
        Bad(std::string("the LLVM instruction ") + LLVMGetValueName(instruction) + " (opcode " +
            std::to_string(LLVMGetInstructionOpcode(instruction)) + ")");
    }
}

Spirv::Id Translator::Binary(LLVMValueRef instruction) {
    const Shape shape = ShapeOf(LLVMTypeOf(instruction));
    const Id type = TypeOf(shape);
    const Id a = Use(LLVMGetOperand(instruction, 0));
    const Id b = Use(LLVMGetOperand(instruction, 1));
    const LLVMOpcode opcode = LLVMGetInstructionOpcode(instruction);
    const auto emit = [&](spv::Op op, Id x, Id y) { return spirv_.Value(op, type, {x, y}); };

    if (shape.kind == Shape::Kind::kBool) {
        switch (opcode) {
        case LLVMAnd:
        case LLVMMul: return emit(spv::Op::OpLogicalAnd, a, b);
        case LLVMOr: return emit(spv::Op::OpLogicalOr, a, b);
        case LLVMXor:
        case LLVMAdd:
        case LLVMSub: return emit(spv::Op::OpLogicalNotEqual, a, b);
        default: return Bad("arithmetic on booleans");
        }
    }
    switch (opcode) {
    case LLVMFAdd: return emit(spv::Op::OpFAdd, a, b);
    case LLVMFSub: return emit(spv::Op::OpFSub, a, b);
    case LLVMFMul: return emit(spv::Op::OpFMul, a, b);
    case LLVMFDiv: return emit(spv::Op::OpFDiv, a, b);
    case LLVMFRem: return emit(spv::Op::OpFRem, a, b);
    case LLVMAdd: return Narrow(emit(spv::Op::OpIAdd, a, b), shape);
    case LLVMSub: return Narrow(emit(spv::Op::OpISub, a, b), shape);
    case LLVMMul: return Narrow(emit(spv::Op::OpIMul, a, b), shape);
    case LLVMUDiv: return emit(spv::Op::OpUDiv, a, b);
    case LLVMURem: return emit(spv::Op::OpUMod, a, b);
    case LLVMSDiv: return Narrow(emit(spv::Op::OpSDiv, SignExtend(a, shape), SignExtend(b, shape)), shape);
    case LLVMSRem: return Narrow(emit(spv::Op::OpSRem, SignExtend(a, shape), SignExtend(b, shape)), shape);
    case LLVMShl: return Narrow(emit(spv::Op::OpShiftLeftLogical, a, b), shape);
    case LLVMLShr: return emit(spv::Op::OpShiftRightLogical, a, b);
    case LLVMAShr: return Narrow(emit(spv::Op::OpShiftRightArithmetic, SignExtend(a, shape), b), shape);
    case LLVMAnd: return emit(spv::Op::OpBitwiseAnd, a, b);
    case LLVMOr: return emit(spv::Op::OpBitwiseOr, a, b);
    case LLVMXor: return emit(spv::Op::OpBitwiseXor, a, b);
    default: return Bad("an arithmetic instruction");
    }
}

Spirv::Id Translator::Compare(LLVMValueRef instruction) {
    const LLVMValueRef left = LLVMGetOperand(instruction, 0);
    const Shape shape = ShapeOf(LLVMTypeOf(left));
    const Id type = spirv_.Vector(spirv_.Bool(), shape.count);
    const Id a = Use(left);
    const Id b = Use(LLVMGetOperand(instruction, 1));
    const auto emit = [&](spv::Op op, Id x, Id y) { return spirv_.Value(op, type, {x, y}); };

    if (LLVMGetInstructionOpcode(instruction) == LLVMFCmp) {
        const auto unordered = [&] {
            const Id a_nan = spirv_.Value(spv::Op::OpIsNan, type, {a});
            const Id b_nan = spirv_.Value(spv::Op::OpIsNan, type, {b});
            return emit(spv::Op::OpLogicalOr, a_nan, b_nan);
        };
        const bool fast_ord = FastMathEnabled() && entry_.reflection.stage == Stage::kFragment;
        switch (LLVMGetFCmpPredicate(instruction)) {
        case LLVMRealOEQ: return emit(spv::Op::OpFOrdEqual, a, b);
        case LLVMRealOGT: return emit(spv::Op::OpFOrdGreaterThan, a, b);
        case LLVMRealOGE: return emit(spv::Op::OpFOrdGreaterThanEqual, a, b);
        case LLVMRealOLT: return emit(spv::Op::OpFOrdLessThan, a, b);
        case LLVMRealOLE: return emit(spv::Op::OpFOrdLessThanEqual, a, b);
        case LLVMRealONE: return emit(spv::Op::OpFOrdNotEqual, a, b);
        case LLVMRealUEQ: return emit(fast_ord ? spv::Op::OpFOrdEqual : spv::Op::OpFUnordEqual, a, b);
        case LLVMRealUGT: return emit(fast_ord ? spv::Op::OpFOrdGreaterThan : spv::Op::OpFUnordGreaterThan, a, b);
        case LLVMRealUGE:
            return emit(fast_ord ? spv::Op::OpFOrdGreaterThanEqual : spv::Op::OpFUnordGreaterThanEqual, a, b);
        case LLVMRealULT: return emit(fast_ord ? spv::Op::OpFOrdLessThan : spv::Op::OpFUnordLessThan, a, b);
        case LLVMRealULE:
            return emit(fast_ord ? spv::Op::OpFOrdLessThanEqual : spv::Op::OpFUnordLessThanEqual, a, b);
        case LLVMRealUNE: return emit(fast_ord ? spv::Op::OpFOrdNotEqual : spv::Op::OpFUnordNotEqual, a, b);
        case LLVMRealUNO: return unordered();
        case LLVMRealORD: return spirv_.Value(spv::Op::OpLogicalNot, type, {unordered()});
        case LLVMRealPredicateTrue: return spirv_.Splat(type, spirv_.ConstantBool(true), shape.count);
        case LLVMRealPredicateFalse: return spirv_.Splat(type, spirv_.ConstantBool(false), shape.count);
        }
        return Bad("a floating-point comparison");
    }

    const LLVMIntPredicate predicate = LLVMGetICmpPredicate(instruction);
    if (shape.kind == Shape::Kind::kBool) {
        if (predicate == LLVMIntEQ) return emit(spv::Op::OpLogicalEqual, a, b);
        if (predicate == LLVMIntNE) return emit(spv::Op::OpLogicalNotEqual, a, b);
        return Bad("an ordering of booleans");
    }
    if (shape.kind != Shape::Kind::kInt) return Bad("a comparison of pointers");
    const auto with_sign = [&](spv::Op op) { return emit(op, SignExtend(a, shape), SignExtend(b, shape)); };
    switch (predicate) {
    case LLVMIntEQ: return emit(spv::Op::OpIEqual, a, b);
    case LLVMIntNE: return emit(spv::Op::OpINotEqual, a, b);
    case LLVMIntUGT: return emit(spv::Op::OpUGreaterThan, a, b);
    case LLVMIntUGE: return emit(spv::Op::OpUGreaterThanEqual, a, b);
    case LLVMIntULT: return emit(spv::Op::OpULessThan, a, b);
    case LLVMIntULE: return emit(spv::Op::OpULessThanEqual, a, b);
    case LLVMIntSGT: return with_sign(spv::Op::OpSGreaterThan);
    case LLVMIntSGE: return with_sign(spv::Op::OpSGreaterThanEqual);
    case LLVMIntSLT: return with_sign(spv::Op::OpSLessThan);
    case LLVMIntSLE: return with_sign(spv::Op::OpSLessThanEqual);
    }
    return Bad("an integer comparison");
}

Spirv::Id Translator::Cast(LLVMValueRef instruction) {
    const LLVMValueRef source = LLVMGetOperand(instruction, 0);
    const Shape from = ShapeOf(LLVMTypeOf(source));
    const Shape to = ShapeOf(LLVMTypeOf(instruction));
    const Id type = TypeOf(to);
    const Id value = Use(source);
    const auto pick = [&](std::uint32_t if_true) {
        return spirv_.Value(spv::Op::OpSelect, type,
                            {value, Splat(to, spirv_.ConstantUint(if_true)), Splat(to, spirv_.ConstantUint(0))});
    };
    switch (LLVMGetInstructionOpcode(instruction)) {
    case LLVMTrunc:
        if (to.kind != Shape::Kind::kBool) return Narrow(value, to);
        {
            const Id low =
                spirv_.Value(spv::Op::OpBitwiseAnd, TypeOf(from), {value, Splat(from, spirv_.ConstantUint(1))});
            return spirv_.Value(spv::Op::OpINotEqual, type, {low, Splat(from, spirv_.ConstantUint(0))});
        }
    case LLVMZExt: return from.kind == Shape::Kind::kBool ? pick(1) : value;
    case LLVMSExt: return Narrow(from.kind == Shape::Kind::kBool ? pick(~0u) : SignExtend(value, from), to);
    case LLVMFPToUI: return Narrow(spirv_.Value(spv::Op::OpConvertFToU, type, {value}), to);
    case LLVMFPToSI: return Narrow(spirv_.Value(spv::Op::OpConvertFToS, type, {value}), to);
    case LLVMUIToFP:
        return spirv_.Value(spv::Op::OpConvertUToF, type, {from.kind == Shape::Kind::kBool ? pick(1) : value});
    case LLVMSIToFP: return spirv_.Value(spv::Op::OpConvertSToF, type, {SignExtend(value, from)});
    default: break;
    }
    // A bitcast.
    const bool numbers = (from.kind == Shape::Kind::kInt || from.kind == Shape::Kind::kFloat) &&
                         (to.kind == Shape::Kind::kInt || to.kind == Shape::Kind::kFloat);
    if (numbers && from.count == to.count && from.bits == 32 && to.bits == 32) {
        return from.kind == to.kind ? value : spirv_.Value(spv::Op::OpBitcast, type, {value});
    }
    // A word as two half floats: each is kept as its 16 bits.
    if (from.kind == Shape::Kind::kInt && from.count == 1 && from.bits == 32 && to.kind == Shape::Kind::kHalf &&
        to.count == 2) {
        const Id low = spirv_.Value(spv::Op::OpBitwiseAnd, spirv_.Uint(), {value, spirv_.ConstantUint(0xFFFF)});
        const Id high = spirv_.Value(spv::Op::OpShiftRightLogical, spirv_.Uint(), {value, spirv_.ConstantUint(16)});
        return spirv_.Value(spv::Op::OpCompositeConstruct, type, {low, high});
    }
    return Bad("a bitcast between differently sized values");
}

Spirv::Id Translator::Shuffle(LLVMValueRef instruction) {
    const Shape to = ShapeOf(LLVMTypeOf(instruction));
    std::vector<std::uint32_t> operands{Use(LLVMGetOperand(instruction, 0)), Use(LLVMGetOperand(instruction, 1))};
    const unsigned count = LLVMGetNumMaskElements(instruction);
    for (unsigned i = 0; i < count; ++i) {
        const int index = LLVMGetMaskValue(instruction, i);
        // SPIR-V marks a component that may hold anything with all bits set.
        operands.push_back(index == LLVMGetUndefMaskElem() ? ~0u : static_cast<std::uint32_t>(index));
    }
    return spirv_.Value(spv::Op::OpVectorShuffle, TypeOf(to), operands);
}

void Translator::Memory(LLVMValueRef call, std::string_view name) {
    const bool set = name.starts_with("llvm.memset.");
    if (!set && !name.starts_with("llvm.memcpy.")) {
        // Markers that change nothing a shader computes.
        const bool marker = name.starts_with("llvm.lifetime.") || name.starts_with("llvm.dbg.") ||
                            name.starts_with("llvm.assume") || name.starts_with("llvm.experimental.noalias");
        if (!marker) Bad("the LLVM intrinsic " + std::string(name));
        return;
    }
    const LLVMValueRef length = LLVMGetOperand(call, 2);
    // Unrolled word by word; the client's shaders clear and copy small arrays.
    constexpr std::uint64_t kMostBytes = 4096;
    if (LLVMIsAConstantInt(length) == nullptr || LLVMConstIntGetZExtValue(length) % 4 != 0 ||
        LLVMConstIntGetZExtValue(length) > kMostBytes) {
        Bad("a memory fill or copy that is not a small, fixed number of words");
        return;
    }
    const std::uint32_t bytes = static_cast<std::uint32_t>(LLVMConstIntGetZExtValue(length));
    const Pointer target = PointerOf(LLVMGetOperand(call, 0));
    Id fill = 0;
    Pointer source;
    if (set) {
        const LLVMValueRef byte = LLVMGetOperand(call, 1);
        if (LLVMIsAConstantInt(byte) == nullptr) {
            Bad("a memory fill with a value chosen at run time");
            return;
        }
        fill = spirv_.ConstantUint(static_cast<std::uint32_t>(LLVMConstIntGetZExtValue(byte) & 0xFF) * 0x01010101u);
    } else {
        source = PointerOf(LLVMGetOperand(call, 1));
    }
    for (std::uint32_t at = 0; at < bytes; at += 4) {
        const Id word = set ? fill : spirv_.Value(spv::Op::OpLoad, spirv_.Uint(), {WordAt(source, at)});
        spirv_.Emit(spv::Op::OpStore, {WordAt(target, at), word});
    }
}

}  // namespace nightcap::air
