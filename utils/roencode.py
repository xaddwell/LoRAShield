import numpy as np
from reedsolo import RSCodec, ReedSolomonError

class RedundantEncoder:
    def __init__(self, ecc_symbols=32, fixed_length=256):  # Increased ecc_symbols from 10 to 32
        """
        Initialize the encoder with Reed-Solomon parameters
        ecc_symbols: number of error correction symbols (increased for better error correction)
        fixed_length: fixed length of output binary string
        """
        self.rs = RSCodec(ecc_symbols)
        self.START_MARKER = bytes([0xFF, 0xFE])  # Start marker
        self.END_MARKER = bytes([0xFF, 0xFF])    # End marker
        self.FIXED_LENGTH = fixed_length
        
        # Calculate maximum message length based on fixed length
        total_bytes = self.FIXED_LENGTH // 8
        marker_bytes = len(self.START_MARKER) + len(self.END_MARKER)
        self.max_message_length = total_bytes - marker_bytes - ecc_symbols
        
    # ... existing char_to_byte and byte_to_char methods ...

    def encode(self, text):
        """
        Encode text with error correction and markers
        Returns: binary string of fixed length
        """
        if len(text) > self.max_message_length:
            raise ValueError(f"Text too long. Maximum length is {self.max_message_length} characters")
            
        # Convert text to bytes
        data = bytes([self.char_to_byte(c) for c in text])
        
        # Pad data to max_message_length
        data = data + bytes([0] * (self.max_message_length - len(data)))
        
        # Add Reed-Solomon error correction
        encoded = self.rs.encode(data)
        
        # Add start and end markers
        final_data = self.START_MARKER + encoded + self.END_MARKER
        
        # Convert to binary string of fixed length
        binary = ''.join(format(b, '08b') for b in final_data)
        
        assert len(binary) == self.FIXED_LENGTH, f"Expected length {self.FIXED_LENGTH}, got {len(binary)}"
        return binary

    def decode(self, binary):
        """
        Decode binary string with error correction
        Returns: original text and number of errors corrected
        """
        if len(binary) != self.FIXED_LENGTH:
            return None, -1
            
        try:
            # Convert binary string to bytes
            byte_data = bytes(int(binary[i:i+8], 2) for i in range(0, len(binary), 8))
            
            # Try to find markers even with errors
            try:
                start = byte_data.index(self.START_MARKER) + len(self.START_MARKER)
                end = byte_data.index(self.END_MARKER)
            except ValueError:
                # If exact markers not found, try approximate position
                start = 2  # Length of START_MARKER
                end = len(byte_data) - 2  # Length of END_MARKER
            
            encoded_data = byte_data[start:end]
            
            # Apply Reed-Solomon error correction
            decoded_data = self.rs.decode(encoded_data)
            message = decoded_data[0]  # Get the message part
            num_errors = len(decoded_data[1])  # Get number of corrections
            
            # Convert bytes back to text, stopping at first null byte
            text = ''
            for b in message:
                if b == 0:  # Stop at padding
                    break
                text += self.byte_to_char(b)
            
            return text, num_errors
            
        except (ReedSolomonError) as e:
            return None, -1

def test_redundant_encoding():
    # Initialize with fixed length of 256 bits
    encoder = RedundantEncoder(ecc_symbols=32, fixed_length=256)
    
    # Test encoding and decoding with no errors
    original_text = "HelloWorld"
    encoded = encoder.encode(original_text)
    print(f"Encoded length: {len(encoded)} bits")
    print(f"Encoded binary: {encoded[:32]}...{encoded[-32:]}")
    
    decoded_text, errors = encoder.decode(encoded)
    print(f"Original: {original_text}")
    print(f"Decoded: {decoded_text}")
    print(f"Errors corrected: {errors}")
    
    # Test with random bit errors
    corrupted = list(encoded)
    num_errors = 5
    error_positions = []
    for _ in range(num_errors):
        pos = np.random.randint(0, len(corrupted))
        error_positions.append(pos)
        corrupted[pos] = '1' if corrupted[pos] == '0' else '0'
    corrupted = ''.join(corrupted)
    
    print(f"\nIntroduced {num_errors} errors at positions: {error_positions}")
    decoded_text, errors = encoder.decode(corrupted)
    print(f"Decoded (with errors): {decoded_text}")
    print(f"Errors corrected: {errors}")

if __name__ == "__main__":
    test_redundant_encoding()