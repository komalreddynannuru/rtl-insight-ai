// Intentionally broken syntax to demonstrate syntax-vs-defect separation
module broken_syntax (
    input  wire a,
    output wire b
);
    always @(posedge a) begin
        b = a;
