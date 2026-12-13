// Licensed under the Apache License v2.0.
// SPDX-License-Identifier: Apache-2.0
//===- MarkNoAliasArgsPass.cpp - Mark pointer arguments llvm.noalias -----===//
//
// Sets the `llvm.noalias` unit attribute on each `!tt.ptr` and memref
// argument of public entry point definitions. The pass encodes the
// user's no-alias guarantee and checks nothing. It is idempotent and leaves
// scalar arguments and existing argument attributes untouched.
//
//===----------------------------------------------------------------------===//

#include "triton-shared/Transform/MarkNoAliasArgs/MarkNoAliasArgs.h"

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/Triton/IR/Types.h"

#define DEBUG_TYPE "mark-noalias-args"

using namespace mlir;
using namespace triton;

namespace mlir::triton {
#define GEN_PASS_DEF_MARKNOALIASARGS
#include "triton-shared/Transform/MarkNoAliasArgs/Passes.h.inc"
} // namespace mlir::triton

namespace {

/// Whether an argument of this type refers to memory and gets the mark.
bool isPointerLike(Type type) {
  return isa<triton::PointerType, MemRefType, UnrankedMemRefType>(type);
}

class MarkNoAliasArgsPass
    : public mlir::triton::impl::MarkNoAliasArgsBase<MarkNoAliasArgsPass> {
public:
  void runOnOperation() override {
    // Spelled out so the pass needs no LLVM dialect dependency.
    StringRef attrName = "llvm.noalias";
    UnitAttr unit = UnitAttr::get(&getContext());
    for (auto func : getOperation().getOps<FunctionOpInterface>()) {
      if (!func.isPublic() || func.isExternal())
        continue;
      for (unsigned i = 0, e = func.getNumArguments(); i < e; ++i) {
        if (!isPointerLike(func.getArgumentTypes()[i]))
          continue;
        if (func.getArgAttr(i, attrName))
          continue;
        func.setArgAttr(i, attrName, unit);
      }
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createMarkNoAliasArgsPass() {
  return std::make_unique<MarkNoAliasArgsPass>();
}
