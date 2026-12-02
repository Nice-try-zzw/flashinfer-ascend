#ifndef MLA_EPILOGUE_CATLASS_UNIT_FLAG_EVENT_FIX_H_
#define MLA_EPILOGUE_CATLASS_UNIT_FLAG_EVENT_FIX_H_

#include "catlass/arch/resource.hpp"

namespace NsMlaEpilogue {

// CATLASS BlockMmadTla leaves l0CEventList uninitialized when unit-flag mode
// is enabled, although its MTE1/M/FIX flags still read the event ID. Initialize
// the single L0C stage's ID without changing the external CATLASS checkout.
template <class Base>
class UnitFlagEventInitBlock : public Base {
public:
    __aicore__ inline explicit UnitFlagEventInitBlock(
        Catlass::Arch::Resource<Catlass::Arch::AtlasA2>& resource) : Base(resource)
    {
        static_assert(Base::ENABLE_UNIT_FLAG, "wrapper is only for CATLASS unit-flag mode");
        this->l0CEventList[0] = 0;
    }
};

} // namespace NsMlaEpilogue

#endif
