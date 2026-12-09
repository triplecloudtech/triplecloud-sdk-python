"""The TripleCloud agent runtime: verifying the bundles a replica is delivered and rebuilding them
from deltas, the port of the Rust SDK's `triplecloud-sdk` crate.
"""

from triplecloud.sdk.delta import (
    BundleDeltaError,
    CopyOutsideBaseError,
    EmptyEditError,
    apply_bundle_delta,
)
from triplecloud.sdk.verification import (
    BUNDLE_SIGNING_CONTEXT,
    BundleVerificationError,
    ExpiredBundleError,
    InvalidSignatureError,
    InvalidSigningKeyError,
    KeyNoLongerValidError,
    MalformedEnvelopeError,
    MalformedSigningKeyListError,
    OtherWorkspaceError,
    PublicSigningKey,
    SdkTooOldError,
    SigningKeyList,
    SigningKeyListError,
    UnknownKeyError,
    UnknownSigningAlgorithmError,
    VerifiedBundle,
    signing_input,
    verify_bundle,
)

__all__ = [
    "BUNDLE_SIGNING_CONTEXT",
    "BundleDeltaError",
    "BundleVerificationError",
    "CopyOutsideBaseError",
    "EmptyEditError",
    "ExpiredBundleError",
    "InvalidSignatureError",
    "InvalidSigningKeyError",
    "KeyNoLongerValidError",
    "MalformedEnvelopeError",
    "MalformedSigningKeyListError",
    "OtherWorkspaceError",
    "PublicSigningKey",
    "SdkTooOldError",
    "SigningKeyList",
    "SigningKeyListError",
    "UnknownKeyError",
    "UnknownSigningAlgorithmError",
    "VerifiedBundle",
    "apply_bundle_delta",
    "signing_input",
    "verify_bundle",
]
