// Intentionally triggers multiple rule-based heuristic warnings for review demo
module style_review (
    input  wire       clk,
    input  wire [1:0] sel,
    input  wire       a,
    output reg        y,
    output reg        z
);
    always @(posedge clk) begin
        y = a; // blocking assignment in sequential block
    end

    always @(*) begin
        case (sel)
            2'b00: z <= 1'b0; // non-blocking assignment in combinational block
            2'b01: z <= 1'b1; // missing default branch
        endcase
    end

    wire [3:0] overflow_hint = 4'd20; // literal exceeds 4-bit unsigned max (15)
endmodule
