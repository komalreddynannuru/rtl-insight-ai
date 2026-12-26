// Compact SystemVerilog ALU slice using always_comb and always_ff
module alu_slice_sv (
    input  logic       clk,
    input  logic [7:0] a,
    input  logic [7:0] b,
    input  logic [1:0] op,
    output logic [7:0] y
);
    logic [7:0] alu_next;

    always_comb begin
        case (op)
            2'b00:   alu_next = a + b;
            2'b01:   alu_next = a - b;
            2'b10:   alu_next = a & b;
            default: alu_next = a ^ b;
        endcase
    end

    always_ff @(posedge clk) begin
        y <= alu_next;
    end
endmodule
